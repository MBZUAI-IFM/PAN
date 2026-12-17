from re import I
from typing import Optional, Dict, Any
import os
import torch
import torch.nn.functional as F
import torch.distributed.nn.functional
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from einops import rearrange
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import (
    USE_PEFT_BACKEND,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
    logger
)
from xfuser.core.distributed import (get_sequence_parallel_rank,
                                     get_sequence_parallel_world_size,
                                     get_sp_group)
from yunchang.globals import PROCESS_GROUP


from .utils import all_to_all_single


flex_attention = torch.compile(flex_attention, dynamic=False)


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

if os.environ.get("DISABLE_FLASH_ATTN_3") is not None:
    FLASH_ATTN_3_AVAILABLE = False
    logger.warning("FlashAttn3 disabled because DISABLE_FLASH_ATTN_3 is set.")
else:
    try:
        from . import flash_attn_interface

        FLASH_ATTN_3_AVAILABLE = True
        logger.info("Using FlashAttn3.")
    except ModuleNotFoundError:
        FLASH_ATTN_3_AVAILABLE = False
        logger.warning("FlashAttn3 is not available.")


def reshape_scale_shift(hidden_states, scale, shift):
    b, f, _, l = scale.shape
    hidden_states = hidden_states.view(b, f, -1, l)
    hidden_states = hidden_states * (1 + scale) + shift
    return hidden_states.view(b, -1, l)


def usp_dit_forward(
    self,
    hidden_states: torch.Tensor,
    timestep: torch.LongTensor,
    encoder_hidden_states: torch.Tensor,
    vlm_encoder_hidden_states: Optional[torch.Tensor] = None,
    encoder_hidden_states_image: Optional[torch.Tensor] = None,
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    hidden_states_mask: Optional[torch.Tensor] = None,
):
    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    else:
        if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
            logger.warning(
                "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
            )

    batch_size, num_channels, num_frames, height, width = hidden_states.shape

    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    assert timestep.shape == (batch_size, num_frames)

    # Get rotary embeddings
    rotary_emb = self.rope(hidden_states)

    # Patch embedding and reshape
    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = hidden_states.flatten(2).transpose(1, 2)

    # Time and condition embeddings
    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = (
        self.condition_embedder(
            timestep.flatten(), encoder_hidden_states, encoder_hidden_states_image
        )
    )
    temb = temb.view(batch_size, num_frames, 1, -1)
    timestep_proj = timestep_proj.view(batch_size, num_frames, 6, -1)

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat(
            [encoder_hidden_states_image, encoder_hidden_states], dim=1
        )

    if self.use_vlm:
        vlm_encoder_hidden_states = self.vlm_proj(vlm_encoder_hidden_states)
        vlm_encoder_hidden_states = self.vlm_condition_embedder(vlm_encoder_hidden_states)
    else:
        vlm_encoder_hidden_states = None

    if self.causal_swin_dpm_block_size is not None:
        if hidden_states_mask is not None:
            raise ValueError(
                "hidden_states_mask is not supported for a causal model."
            )
        block_mask = self._get_causal_block_mask(
            post_patch_num_frames, post_patch_height, post_patch_width, self.device
        )
    elif hidden_states_mask is not None:
        block_mask = self._get_valid_frame_block_mask(
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            hidden_states_mask,
            self.device,
        )
    else:
        block_mask = None

    rank = get_sequence_parallel_rank()
    world_size = get_sequence_parallel_world_size()
    hidden_states = hidden_states[:, rank::world_size]
    rotary_emb = rotary_emb[:, :, rank::world_size]

    # Transformer blocks
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        for block in self.blocks:
            hidden_states = self._gradient_checkpointing_func(
                block,
                hidden_states,
                encoder_hidden_states,
                vlm_encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                block_mask,
            )
    else:
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                vlm_encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                block_mask,
            )


    shift, scale = (self.scale_shift_table.unsqueeze(1) + temb).chunk(2, dim=2)
    # hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = reshape_scale_shift(
        self.norm_out(hidden_states.float()), scale, shift
    ).type_as(hidden_states)
    hidden_states = self.proj_out(hidden_states)

    if torch.is_inference_mode_enabled():
        # Sequence Parallel: Gather results back
        hidden_states = get_sp_group().all_gather(hidden_states.contiguous(), dim=2)

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
    else:
        output = hidden_states

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)

    return Transformer2DModelOutput(sample=output)


@torch.autocast("cuda", enabled=False)
def apply_rotary_emb(hidden_states: torch.Tensor, freqs: torch.Tensor):
    hidden_states = hidden_states.to(torch.float32)
    x_rotated = torch.view_as_complex(hidden_states.unflatten(3, (-1, 2)))
    _, seq, _, h = x_rotated.shape
    x_out = torch.view_as_real(x_rotated * freqs.view(seq, 1, h)).flatten(3, 4)
    return x_out.to(torch.bfloat16)


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if FLASH_ATTN_3_AVAILABLE:
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
    else:
        q = rearrange(q, "b s h d -> b h s d")
        k = rearrange(k, "b s h d -> b h s d")
        v = rearrange(v, "b s h d -> b h s d")
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b h s d -> b s h d")
    return x


class xFuserWanAttnProcessor2_0:
    def __init__(self, cross_attn=False):
        self.cross_attn = cross_attn

    @staticmethod
    def calculate_cross_attn_kv(attn: Attention, encoder_hidden_states: torch.Tensor):
        key = attn.to_k(encoder_hidden_states)
        key = attn.norm_k(key) if hasattr(attn, 'norm_k') else key
        value = attn.to_v(encoder_hidden_states)

        return key, value
    
    @staticmethod
    def seq_parallel_to_head_parallel(inp: torch.Tensor):
        ws = get_sequence_parallel_world_size()
        inp = rearrange(inp, "b sn (hn n) d -> n b sn hn d", n=ws)
        out = all_to_all_single(inp, group=PROCESS_GROUP.ULYSSES_PG)
        out = rearrange(out, "n b sn hn d -> b hn (sn n) d")  #.contiguous()
        return out
    
    @staticmethod
    def head_parallel_to_seq_parallel(inp: torch.Tensor):
        ws = get_sequence_parallel_world_size()
        inp = rearrange(inp, "b hn (sn n) d -> n b hn sn d", n=ws)
        out = all_to_all_single(inp, group=PROCESS_GROUP.ULYSSES_PG)
        out = rearrange(out, "n b hn sn d -> b sn (hn n d)")  #.contiguous()
        return out
    
    @staticmethod
    def seq_parallel_to_head_parallel_flash_attn(inp: torch.Tensor):
        ws = get_sequence_parallel_world_size()
        inp = rearrange(inp, "b sn (hn n) d -> n b sn hn d", n=ws)
        out = all_to_all_single(inp, group=PROCESS_GROUP.ULYSSES_PG)
        out = rearrange(out, "n b sn hn d -> b (sn n) hn d").contiguous()
        return out
    
    @staticmethod
    def head_parallel_to_seq_parallel_flash_attn(inp: torch.Tensor):
        ws = get_sequence_parallel_world_size()
        inp = rearrange(inp, "b (sn n) hn d -> n b sn hn d", n=ws)
        out = all_to_all_single(inp, group=PROCESS_GROUP.ULYSSES_PG)
        out = rearrange(out, "n b sn hn d -> b sn (hn n d)")  #.contiguous()
        return out

    def __call__(self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        block_mask: Optional[BlockMask] = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            # TODO: handle attention_mask if necessary for FlashAttn3
            raise NotImplementedError()

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        if hasattr(attn, 'norm_q'):
            query = attn.norm_q(query)

        if self.cross_attn:
            assert rotary_emb is None, "rotary_emb is not supported for cross attention"
            key, value = self.calculate_cross_attn_kv(attn, encoder_hidden_states)
            
            f = key.shape[1]
            query = rearrange(query, "b (f hw) (h e) -> (b f) hw h e", f=f, h=attn.heads)
            key = rearrange(key, "b f s (h e) -> (b f) s h e", h=attn.heads)
            value = rearrange(value, "b f s (h e) -> (b f) s h e", h=attn.heads)
            hidden_states = scaled_dot_product_attention(query, key, value)
            hidden_states = rearrange(hidden_states, "(b f) hw h e -> b (f hw) (h e)", f=f)
        elif block_mask is None:
            key = attn.to_k(encoder_hidden_states)
            if hasattr(attn, 'norm_k'):
                key = attn.norm_k(key)
            value = attn.to_v(encoder_hidden_states)
            query = rearrange(query, "... s (h e) -> ... s h e", h=attn.heads)
            key = rearrange(key, "... s (h e) -> ... s h e", h=attn.heads)
            value = rearrange(value, "... s (h e) -> ... s h e", h=attn.heads)

            if rotary_emb is not None:
                query = apply_rotary_emb(query, rotary_emb)
                key = apply_rotary_emb(key, rotary_emb)

            qkv = torch.cat([query, key, value]).contiguous()
            qkv = self.seq_parallel_to_head_parallel_flash_attn(qkv)
            qkv = torch.chunk(qkv, 3, dim=0)
            query, key, value = qkv
            out = scaled_dot_product_attention(query, key, value)
            hidden_states = self.head_parallel_to_seq_parallel_flash_attn(out)
        else:
            key = attn.to_k(encoder_hidden_states)
            if hasattr(attn, 'norm_k'):
                key = attn.norm_k(key)
            value = attn.to_v(encoder_hidden_states)
            query = rearrange(query, "... s (h e) -> ... s h e", h=attn.heads)
            key = rearrange(key, "... s (h e) -> ... s h e", h=attn.heads)
            value = rearrange(value, "... s (h e) -> ... s h e", h=attn.heads)

            if rotary_emb is not None:
                query = apply_rotary_emb(query, rotary_emb)
                key = apply_rotary_emb(key, rotary_emb)

            qkv = torch.cat([query, key, value]).contiguous()
            qkv = self.seq_parallel_to_head_parallel(qkv)
            qkv = torch.chunk(qkv, 3, dim=0)
            query, key, value = qkv

            out = flex_attention(query, key, value, block_mask=block_mask)

            hidden_states = self.head_parallel_to_seq_parallel(out)

        hidden_states = hidden_states.type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states
