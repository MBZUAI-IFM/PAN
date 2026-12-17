import functools
import os
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import (
    WanAttnProcessor2_0,
    WanTimeTextImageEmbedding,
    WanTransformer3DModel,
    WanTransformerBlock,
)
from diffusers.models.attention_processor import Attention
from diffusers.models.normalization import RMSNorm
from diffusers.models.embeddings import PixArtAlphaTextProjection
from diffusers.utils import (
    USE_PEFT_BACKEND,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)
from einops import rearrange
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torch.nn.attention.flex_attention import flex_attention  as _flex_attention

from .utils import ignore_init_empty_weights, ignore_no_init_weights
from .xdit_context_parallel import usp_dit_forward, xFuserWanAttnProcessor2_0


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


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if FLASH_ATTN_3_AVAILABLE:
        dtype = v.dtype
        q = rearrange(q, "b h s d -> b s h d").to(torch.bfloat16)
        k = rearrange(k, "b h s d -> b s h d").to(torch.bfloat16)
        v = rearrange(v, "b h s d -> b s h d").to(torch.bfloat16)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s h d -> b h s d").to(dtype)
    else:
        x = F.scaled_dot_product_attention(q, k, v)
    return x


# XXX: For some reason FSDP doesn't work if dynamic=False.
# CausVid has dynamic set to False.
# Not sure how much a performance difference that makes.
flex_attention = torch.compile(_flex_attention)


class FlashAttn3WanAttnProcessor2_0(WanAttnProcessor2_0):
    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            # TODO: handle attention_mask if necessary for FlashAttn3
            # I think this case is never used by the Wan model.
            raise NotImplementedError()

        if attn.add_k_proj is not None:
            # TODO: support I2V conditoning if necessary
            raise NotImplementedError()

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = rearrange(query, "... s (h e) -> ... h s e", h=attn.heads)
        key = rearrange(key, "... s (h e) -> ... h s e", h=attn.heads)
        value = rearrange(value, "... s (h e) -> ... h s e", h=attn.heads)

        if rotary_emb is not None:

            def apply_rotary_emb(hidden_states: torch.Tensor, freqs: torch.Tensor):
                x_rotated = torch.view_as_complex(
                    hidden_states.to(torch.float64).unflatten(3, (-1, 2))
                )
                x_out = torch.view_as_real(x_rotated * freqs).flatten(3, 4)
                return x_out.type_as(hidden_states)

            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)

        if block_mask is not None:
            # Causal hidden_states to hidden_states self attention
            hidden_states = flex_attention(
                query.bfloat16(),
                key.bfloat16(),
                value.bfloat16(),
                block_mask=block_mask,
            )  # type: ignore
            hidden_states = hidden_states.to(value.dtype)
        elif len(key.shape) == 5:
            # Frame-wise hidden_states to encoder_hidden_states cross attention
            # key & value: (b, f, h, s, e), query: (b, h, fhw, e)
            # Here each frame has an individual prompt (f dimension).
            # We only do cross attention between matching frames / prompts.
            b, f = key.shape[:2]

            # Merge frame dimension into batch because
            # flash attn 3 only supports (batch_size, seqlen, nheads, headdim).
            query = rearrange(query, "b h (f hw) e -> (b f) h hw e", f=f)
            key = rearrange(key, "b f h s e -> (b f) h s e")
            value = rearrange(value, "b f h s e -> (b f) h s e")

            hidden_states = scaled_dot_product_attention(query, key, value)
            hidden_states = rearrange(
                hidden_states, "(b f) h hw e -> b h (f hw) e", b=b
            )
        else:
            # Normal, bidirectional attention
            hidden_states = scaled_dot_product_attention(query, key, value)

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def reshape_scale_shift(hidden_states, scale, shift):
    b, f, _, l = scale.shape
    hidden_states = hidden_states.view(b, f, -1, l)
    hidden_states = hidden_states * (1 + scale) + shift
    return hidden_states.view(b, -1, l)


def reshape_gate(hidden_states, target, gate):
    b, f, _, l = gate.shape
    hidden_states = hidden_states.view(b, f, -1, l)
    target = target.view(b, f, -1, l)
    hidden_states = hidden_states + target * gate
    return hidden_states.view(b, -1, l)


class PanWanTransformerBlock(WanTransformerBlock):

    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        qk_norm="rms_norm_across_heads",
        cross_attn_norm=False,
        eps=0.000001,
        added_kv_proj_dim=None,
        use_vlm=False,
        vlm_fuse: Literal["alpha_scalar", "linear"] = "alpha_scalar",
    ):
        super().__init__(
            dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
        )
        self.use_vlm = use_vlm

        self.attn1.set_processor(xFuserWanAttnProcessor2_0())
        self.attn2.set_processor(xFuserWanAttnProcessor2_0(cross_attn=True))

        if use_vlm:
            with ignore_init_empty_weights(), ignore_no_init_weights():
                self.attn3 = Attention(
                    query_dim=dim,
                    heads=num_heads,
                    kv_heads=num_heads,
                    dim_head=dim // num_heads,
                    qk_norm=qk_norm,
                    eps=eps,
                    bias=True,
                    cross_attention_dim=None,
                    out_bias=True,
                    added_kv_proj_dim=added_kv_proj_dim,
                    added_proj_bias=True,
                    processor=xFuserWanAttnProcessor2_0(cross_attn=True),
                )
                self.vlm_fuse = vlm_fuse
                if vlm_fuse == "alpha_scalar":
                    self.vlm_attn_alpha = nn.Parameter(torch.zeros(1, device='cpu'))
                elif vlm_fuse == "linear":
                    self.vlm_attn_act_fn = nn.SiLU()
                    self.vlm_attn_linear = nn.Linear(dim, dim, bias=False)
                    torch.nn.init.zeros_(self.vlm_attn_linear.weight)
                else:
                    assert False, f"Unknown VLM condition fusion method: {vlm_fuse}"

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        vlm_encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table.unsqueeze(1) + temb.float()
        ).chunk(6, dim=2)

        # 1. Self-attention
        # norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        norm_hidden_states = reshape_scale_shift(
            self.norm1(hidden_states.float()), scale_msa, shift_msa
        ).type_as(hidden_states)
        attn_output = self.attn1(
            hidden_states=norm_hidden_states,
            rotary_emb=rotary_emb,
            block_mask=block_mask,
        )
        # hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)
        hidden_states = reshape_gate(
            hidden_states.float(), attn_output, gate_msa
        ).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

        if self.use_vlm:
            vlm_attn_output = self.attn3(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=vlm_encoder_hidden_states,
            )
            if self.vlm_fuse == "alpha_scalar":
                attn_output = (1 - self.vlm_attn_alpha) * attn_output + self.vlm_attn_alpha * vlm_attn_output
            elif self.vlm_fuse == "linear":
                attn_output = attn_output + self.vlm_attn_linear(self.vlm_attn_act_fn(vlm_attn_output))

        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        # norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
        #     hidden_states
        # )
        norm_hidden_states = reshape_scale_shift(
            self.norm3(hidden_states.float()), c_scale_msa, c_shift_msa
        ).type_as(hidden_states)
        ff_output = self.ffn(norm_hidden_states)
        # hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)
        hidden_states = reshape_gate(
            hidden_states.float(), ff_output.float(), c_gate_msa
        ).type_as(hidden_states)

        return hidden_states


class PanWanTimeTextImageEmbedding(WanTimeTextImageEmbedding):
    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
    ):
        timestep = self.timesteps_proj(timestep)

        time_embedder_dtype = self.time_embedder.linear_1.weight.dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(self.act_fn(temb))

        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(
                encoder_hidden_states_image
            )

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class PanWanTransformer3DModel(WanTransformer3DModel):
    _no_split_modules = ["PanWanTransformerBlock"]

    def __init__(
        self,
        patch_size: Tuple[int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        text_dim: int = 4096,
        freq_dim: int = 256,
        image_dim: Optional[int] = None,
        causal_swin_dpm_block_size: int | None = None,
        vlm_hidden_dim: Optional[int] = None,
        vlm_fuse: Literal["alpha_scalar", "linear"] = "alpha_scalar",
        *args,
        **kwargs
    ) -> None:
        super().__init__(
            *args,
            patch_size=patch_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            cross_attn_norm=cross_attn_norm,
            qk_norm=qk_norm,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            rope_max_seq_len=rope_max_seq_len,
            text_dim=text_dim,
            freq_dim=freq_dim,
            image_dim=image_dim,
            **kwargs,
        )
        inner_dim = num_attention_heads * attention_head_dim

        self.condition_embedder = PanWanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
        )
        with ignore_init_empty_weights(), ignore_no_init_weights():
            if vlm_hidden_dim is not None:
                self.use_vlm = True
                self.vlm_proj = nn.Linear(vlm_hidden_dim, text_dim)
                self.vlm_condition_embedder = PixArtAlphaTextProjection(text_dim, inner_dim, act_fn="gelu_tanh")
            else:
                self.use_vlm = False

        self.blocks = nn.ModuleList(
            [
                PanWanTransformerBlock(
                    inner_dim,
                    ffn_dim,
                    num_attention_heads,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                    added_kv_proj_dim,
                    self.use_vlm,
                    vlm_fuse,
                )
                for _ in range(num_layers)
            ]
        )
        self.causal_swin_dpm_block_size = causal_swin_dpm_block_size

        # https://pytorch.org/blog/flexattention/#q-when-should-we-recompute-the-blockmask
        # Cache the block mask when possible.
        self._get_causal_block_mask = functools.lru_cache(maxsize=1)(
            self._get_causal_block_mask
        )

    # def forward(
    #     self,
    #     hidden_states: torch.Tensor,
    #     timestep: torch.LongTensor,
    #     encoder_hidden_states: torch.Tensor,
    #     vlm_encoder_hidden_states: Optional[torch.Tensor] = None,
    #     encoder_hidden_states_image: Optional[torch.Tensor] = None,
    #     return_dict: bool = True,
    #     attention_kwargs: Optional[Dict[str, Any]] = None,
    #     hidden_states_mask: torch.Tensor | None = None,  # (batch_size, num_frames)
    # ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    #     if attention_kwargs is not None:
    #         attention_kwargs = attention_kwargs.copy()
    #         lora_scale = attention_kwargs.pop("scale", 1.0)
    #     else:
    #         lora_scale = 1.0

    #     if USE_PEFT_BACKEND:
    #         # weight the lora layers by setting `lora_scale` for each PEFT layer
    #         scale_lora_layers(self, lora_scale)
    #     else:
    #         if (
    #             attention_kwargs is not None
    #             and attention_kwargs.get("scale", None) is not None
    #         ):
    #             logger.warning(
    #                 "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
    #             )

    #     batch_size, num_channels, num_frames, height, width = hidden_states.shape

    #     p_t, p_h, p_w = self.config.patch_size
    #     post_patch_num_frames = num_frames // p_t
    #     post_patch_height = height // p_h
    #     post_patch_width = width // p_w

    #     assert timestep.shape == (batch_size, num_frames)

    #     rotary_emb = self.rope(hidden_states)

    #     hidden_states = self.patch_embedding(hidden_states)
    #     hidden_states = hidden_states.flatten(2).transpose(1, 2)

    #     temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = (
    #         self.condition_embedder(
    #             timestep.flatten(), encoder_hidden_states, encoder_hidden_states_image
    #         )
    #     )
    #     temb = temb.view(batch_size, num_frames, 1, -1)
    #     timestep_proj = timestep_proj.view(batch_size, num_frames, 6, -1)

    #     if encoder_hidden_states_image is not None:
    #         encoder_hidden_states = torch.concat(
    #             [encoder_hidden_states_image, encoder_hidden_states], dim=1
    #         )

    #     if self.use_vlm:
    #         vlm_encoder_hidden_states = self.vlm_proj(vlm_encoder_hidden_states)
    #         vlm_encoder_hidden_states = self.vlm_condition_embedder(vlm_encoder_hidden_states)
    #     else:
    #         vlm_encoder_hidden_states = None

    #     if self.causal_swin_dpm_block_size is not None:
    #         if hidden_states_mask is not None:
    #             raise ValueError(
    #                 "hidden_states_mask is not supported for a causal model."
    #             )
    #         # Create a causal attention mask
    #         block_mask = self._get_causal_block_mask(
    #             post_patch_num_frames, post_patch_height, post_patch_width, self.device
    #         )
    #     elif hidden_states_mask is not None:
    #         block_mask = self._get_valid_frame_block_mask(
    #             post_patch_num_frames,
    #             post_patch_height,
    #             post_patch_width,
    #             hidden_states_mask,
    #             self.device,
    #         )
    #     else:
    #         block_mask = None

    #     # 4. Transformer blocks
    #     if torch.is_grad_enabled() and self.gradient_checkpointing:
    #         for block in self.blocks:
    #             hidden_states = self._gradient_checkpointing_func(
    #                 block,
    #                 hidden_states,
    #                 encoder_hidden_states,
    #                 vlm_encoder_hidden_states,
    #                 timestep_proj,
    #                 rotary_emb,
    #                 block_mask,
    #             )
    #     else:
    #         for block in self.blocks:
    #             hidden_states = block(
    #                 hidden_states,
    #                 encoder_hidden_states,
    #                 vlm_encoder_hidden_states,
    #                 timestep_proj,
    #                 rotary_emb,
    #                 block_mask,
    #             )

    #     # 5. Output norm, projection & unpatchify
    #     shift, scale = (self.scale_shift_table.unsqueeze(1) + temb).chunk(2, dim=2)
    #     # hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    #     hidden_states = reshape_scale_shift(
    #         self.norm_out(hidden_states.float()), scale, shift
    #     ).type_as(hidden_states)
    #     hidden_states = self.proj_out(hidden_states)

    #     hidden_states = hidden_states.reshape(
    #         batch_size,
    #         post_patch_num_frames,
    #         post_patch_height,
    #         post_patch_width,
    #         p_t,
    #         p_h,
    #         p_w,
    #         -1,
    #     )
    #     hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    #     output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    #     if USE_PEFT_BACKEND:
    #         # remove `lora_scale` from each PEFT layer
    #         unscale_lora_layers(self, lora_scale)

    #     if not return_dict:
    #         return (output,)

    #     return Transformer2DModelOutput(sample=output)

    forward = usp_dit_forward

    def _get_causal_block_mask(
        self, post_patch_num_frames, post_patch_height, post_patch_width, device
    ):
        sequence_length = post_patch_num_frames * post_patch_height * post_patch_width
        block_size = post_patch_height * post_patch_width

        def get_block_index(patch_index):
            # If num_frames=7, causal_swin_dpm_block_size=3,
            # [get_block_index(i) for i in range(7)] should look like
            # [-3, -2, -2, -2, -1, -1, -1].
            frame_index = patch_index // block_size - post_patch_num_frames
            block_index = frame_index // self.causal_swin_dpm_block_size
            return block_index

        def mask_mod(b, h, q_idx, kv_idx):
            return get_block_index(q_idx) >= get_block_index(kv_idx)

        block_mask = torch.compile(create_block_mask)(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=sequence_length,
            KV_LEN=sequence_length,
            device=device,
        )

        return block_mask

    def _get_valid_frame_block_mask(
        self,
        post_patch_num_frames,
        post_patch_height,
        post_patch_width,
        hidden_states_mask,
        device,
    ):
        """Create a block mask for a non-causal model to mask out padding frames."""

        # A mask is not required if all frames are valid
        if hidden_states_mask.all():
            return None

        sequence_length = post_patch_num_frames * post_patch_height * post_patch_width
        block_size = post_patch_height * post_patch_width

        batch_size = hidden_states_mask.shape[0]
        assert hidden_states_mask.shape[1] == post_patch_num_frames

        def is_valid_frame(batch_index, patch_index):
            frame_index = patch_index // block_size
            return hidden_states_mask[batch_index, frame_index]

        def mask_mod(b, h, q_idx, kv_idx):
            return is_valid_frame(b, q_idx) & is_valid_frame(b, kv_idx)

        block_mask = create_block_mask(
            mask_mod,
            B=batch_size,
            H=None,
            Q_LEN=sequence_length,
            KV_LEN=sequence_length,
            device=device,
        )

        return block_mask
