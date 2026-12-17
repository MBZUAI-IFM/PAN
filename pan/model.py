import re

from einops import rearrange
import torch
from peft import LoraConfig
from transformers import PreTrainedModel, AutoTokenizer, UMT5EncoderModel
from transformers.feature_extraction_utils import BatchFeature
from xfuser.core.distributed import get_sequence_parallel_rank, get_sequence_parallel_world_size
from yunchang.globals import PROCESS_GROUP

from .flow_match_scheduler import FlowMatchScheduler
from .configuration import PanWanConfig
from .wan_model_patch import PanWanTransformer3DModel
from .qwen2_5_vl_model_patch import Qwen2_5_VLQueryModel
from .utils import ignore_init_empty_weights, filter_stderr_messages


class PanWanModel(PreTrainedModel):
    config_class = PanWanConfig
    supports_gradient_checkpointing = True
    main_input_name = "latents"
    _no_split_modules = ["PanWanTransformerBlock"]

    def __init__(self, config: PanWanConfig):
        super().__init__(config)

        self.noise_scheduler = FlowMatchScheduler(
            shift=config.scheduler_shift, sigma_min=0.0, extra_one_step=True
        )
        self.noise_scheduler.set_timesteps(config.num_train_timesteps, training=True)
        self.timesteps = torch.cat(
            (
                self.noise_scheduler.timesteps,
                torch.zeros_like(self.noise_scheduler.timesteps[:1]),
            )
        )

        with ignore_init_empty_weights(ignore=config.lora_rank is not None):
            if config.vlm_model_name_or_path:
                self.use_vlm = True
                with filter_stderr_messages("Some weights of Qwen2_5_VLQueryModel were not initialized from the model checkpoint at",
                                            "You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.",
                                            "You are attempting to use Flash Attention 2.0",
                                            "Flash Attention 2.0 only supports torch.float16 and torch.bfloat16 dtypes, but the current dype in"):
                    self.vlm = Qwen2_5_VLQueryModel.from_pretrained(
                        config.vlm_model_name_or_path,
                        query_token_id=config.vlm_query_token_id,
                        query_length=config.vlm_query_length,
                        freeze_vlm=config.vlm_freeze,
                        attn_implementation="flash_attention_2",
                    )
                vlm_hidden_dim = self.vlm.config.hidden_size
            else:
                self.use_vlm = False
                vlm_hidden_dim = None

            causal_swin_dpm_block_size = (
                config.denoising_chunk_size if config.causal else None
            )
            with filter_stderr_messages("Some weights of PanWanTransformer3DModel were not initialized from the model checkpoint at",
                                        "You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.",
                                        enabled=self.use_vlm):
                self.model = PanWanTransformer3DModel.from_pretrained(
                    config.model_id,
                    subfolder=config.model_subfolder,
                    causal_swin_dpm_block_size=causal_swin_dpm_block_size,
                    vlm_hidden_dim=vlm_hidden_dim,
                    vlm_fuse=config.vlm_fuse,
                )

        if config.lora_rank is not None:
            lora_config = LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_rank,
                init_lora_weights=True,
                target_modules=[
                    "to_k",
                    "to_q",
                    "to_v",
                    "to_out.0",
                    "ffn.net.0.proj",
                    "ffn.net.2",
                ],
            )
            self.model.add_adapter(lora_config)

            # If we use LoRA, don't save model parameters.
            self._keys_to_ignore_on_save = [
                name
                for name, param in self.named_parameters()
                if not param.requires_grad
            ]
            self._keys_to_ignore_on_load_missing = [
                f"^{re.escape(name)}$" for name in self._keys_to_ignore_on_save
            ]

        if config.cfg_dropout_ratio is not None:
            if config.cfg_random_init:
                shape = (config.text_max_sequence_length, self.model.config.text_dim)
                negative_embeddings = torch.randn(shape)
            else:
                negative_embeddings = self._get_negative_prompt_embeddings()

            if config.cfg_learnable_negative_prompt:
                self.negative_embeddings = torch.nn.Parameter(negative_embeddings)
            else:
                self.register_buffer("negative_embeddings", negative_embeddings)

        else:
            self.register_buffer("negative_embeddings", None)

    def forward(
        self,
        latents: torch.Tensor,
        text_embedding: torch.Tensor,
        vlm_inputs: BatchFeature | None = None,
        padding: torch.Tensor | None = None,
    ):
        batch_size, _, latent_num_frames, _, _ = latents.shape

        # Prompt shape sanity check
        if self.config.one_prompt_per_frame:
            embedding_shape = (
                batch_size,
                latent_num_frames,
                self.config.text_max_sequence_length,
                self.model.config.text_dim,  # type: ignore
            )
        else:
            embedding_shape = (
                batch_size,
                self.config.text_max_sequence_length,
                self.model.config.text_dim,  # type: ignore
            )

        if text_embedding.shape != embedding_shape:
            raise ValueError(f"Expect text_embedding of shape {embedding_shape}")

        # CFG dropout
        if self.config.cfg_dropout_ratio is not None:
            dropout = torch.bernoulli(
                torch.full(
                    text_embedding.shape[:-2],
                    self.config.cfg_dropout_ratio,
                )
            )
            dropout = dropout.to(device=text_embedding.device, dtype=torch.bool)
            text_embedding = torch.where(
                dropout[..., None, None],
                self.negative_embeddings.expand_as(text_embedding),
                text_embedding,
            )

        ## Start train the model
        # noise: [batchsize, latent_channel, latent_num_frames, latent_height, latent_width]
        if torch.distributed.get_rank(PROCESS_GROUP.ULYSSES_PG) == 0:
            noise = torch.randn_like(latents)
        else:
            noise = torch.empty_like(latents)
        torch.distributed.broadcast(noise, group_src=0, group=PROCESS_GROUP.ULYSSES_PG)

        if not self.config.random_timestep and not self.config.uniform_timestep:
            timestep_ids = self.sample_swin_dpm_timesteps_ids(
                batch_size, latent_num_frames, padding
            )
        elif self.config.random_timestep and not self.config.uniform_timestep:
            timestep_ids = torch.randint(
                self.config.num_train_timesteps + 1,
                size=(batch_size, latent_num_frames),
            )
        elif not self.config.random_timestep and self.config.uniform_timestep:
            timestep_ids = torch.randint(
                self.config.num_train_timesteps, size=(batch_size, 1)
            ).repeat_interleave(latent_num_frames, dim=-1)
        else:
            raise ValueError(
                "random_timestep and uniform_timestep can't be true at the same time."
            )

        timesteps = self.timesteps[timestep_ids].to(self.device)
        noisy_latents = self.noise_scheduler.batch_add_frame_noise(
            latents, noise, timesteps
        )

        # Whether the frame in inside of the Swin-DPM staircase / requires loss.
        not_condition_frame = (
            timestep_ids.view(batch_size, 1, latent_num_frames, 1, 1)
            < self.config.num_train_timesteps
        ).to(self.device)

        if self.config.history_timestep == 0:
            history_latents = latents
        else:
            # Add some baseline noise to the condition frames.
            history_time_ids = torch.full_like(
                timestep_ids, fill_value=-self.config.history_timestep
            )
            history_timesteps = self.timesteps[history_time_ids].to(self.device)
            history_latents = self.noise_scheduler.batch_add_frame_noise(
                latents, noise, history_timesteps
            ).to(noisy_latents)

            # Also update the timesteps
            timesteps = torch.where(
                not_condition_frame.view(timesteps.shape),
                timesteps,
                history_timesteps,
            )

        noisy_latents = torch.where(not_condition_frame, noisy_latents, history_latents)
        noisy_latents = noisy_latents.to(dtype=self.dtype)

        # Create a valid frame mask for non-causal bootstrap training.
        if not self.config.causal and self.config.bootstrap_training:
            hidden_states_mask = not_condition_frame.clone()
            hidden_states_mask = hidden_states_mask.view(batch_size, latent_num_frames)
            num_condition_frames = (
                latent_num_frames
                - self.config.denoising_chunk_count * self.config.denoising_chunk_size
            )
            # We don't touch the condition frames and they are always valid.
            hidden_states_mask[:, :num_condition_frames] = True
        else:
            hidden_states_mask = None

        training_target = self.noise_scheduler.training_target(
            latents, noise, timesteps
        )

        if self.use_vlm:
            vlm_encoder_hidden_states = self.vlm(**vlm_inputs, use_cache=False)
        else:
            vlm_encoder_hidden_states = None

        noise_pred = self.model(
            hidden_states=noisy_latents,
            hidden_states_mask=hidden_states_mask,
            timestep=timesteps,
            encoder_hidden_states=text_embedding,
            vlm_encoder_hidden_states=vlm_encoder_hidden_states,
            attention_kwargs=None,
            return_dict=False,
        )[0]

        p_t, p_h, p_w = self.model.config.patch_size
        training_target = rearrange(
            training_target,
            "b c (t p_t) (h p_h) (w p_w) -> b (t h w) (p_t p_h p_w c)",
            p_t=p_t, p_h=p_h, p_w=p_w,
        )
        rank = get_sequence_parallel_rank()
        world_size = get_sequence_parallel_world_size()
        training_target = training_target[:, rank::world_size]

        # mse loss with weights
        weights = self.noise_scheduler.batch_frame_training_weight(timesteps)
        weights = weights.to(self.device).view(batch_size, latent_num_frames, 1)

        loss = (noise_pred.float() - training_target.float()) ** 2
        loss = rearrange(loss, "b (t hw) c -> b t (hw c)", t=latent_num_frames)
        not_condition_frame = not_condition_frame.view(batch_size, latent_num_frames)
        # Don't compute loss on frames on condition frames.
        loss = (weights * loss)[not_condition_frame]
        loss = loss.mean()

        return {"loss": loss}

    def sample_swin_dpm_timesteps_ids(
        self,
        batch_size: int,
        latent_num_frames: int,
        padding: torch.Tensor | None = None,
    ) -> torch.Tensor:  # [B, F]
        denoising_chunk_size = self.config.denoising_chunk_size
        denoising_chunk_count = self.config.denoising_chunk_count
        condition_frame_count = self.config.condition_frame_count

        if denoising_chunk_size is None:
            not_condition_frame_count = latent_num_frames - condition_frame_count
            assert not_condition_frame_count % denoising_chunk_count == 0
            denoising_chunk_size = not_condition_frame_count // denoising_chunk_count

        if condition_frame_count is None:
            condition_frame_count = (
                latent_num_frames - denoising_chunk_size * denoising_chunk_count
            )
            assert condition_frame_count >= 0

        num_train_timesteps = self.config.num_train_timesteps

        assert num_train_timesteps % denoising_chunk_count == 0
        steps_per_chunk = num_train_timesteps // denoising_chunk_count

        # Staircase noise schedule for denoising_chunk_count chunks of denoising_chunk_size
        group_indices = torch.arange(denoising_chunk_count).expand(batch_size, -1)

        if self.config.bootstrap_training:
            if padding is None:
                raise ValueError(
                    "The training dataset must provide `overlap` if `bootstrap_training` is set."
                )

            # Randomly shift the group indices to the left to simulate a incomplete round
            shift = torch.randint(denoising_chunk_count, size=(batch_size, 1))
            # Only shift samples where there's no padding (the starting case)
            shift_mask = (padding.to(shift) == 0)[:, None]
            group_indices = group_indices + shift * shift_mask

        group_indices = group_indices.repeat_interleave(denoising_chunk_size, dim=1)
        random_offset = torch.randint(steps_per_chunk, size=(batch_size, 1))
        timestep_ids = group_indices * steps_per_chunk + random_offset

        timestep_ids = torch.where(
            group_indices < denoising_chunk_count,
            # Normal case:
            # index 0 gets mapped to the highest noise, so we need to invert timestep_ids.
            num_train_timesteps - timestep_ids - 1,
            # The remaining part of the incomplete rounds in bootstrap_training.
            # Set the timestep to num_train_timesteps so they don't contribute to the loss.
            torch.full_like(timestep_ids, fill_value=num_train_timesteps),
        )

        assert timestep_ids.shape == (
            batch_size,
            denoising_chunk_count * denoising_chunk_size,
        )

        # Use the rest for conditioning (zero noise)
        condition_timestep_ids = torch.full(
            (batch_size, condition_frame_count),
            fill_value=num_train_timesteps,
        )
        return torch.cat((condition_timestep_ids, timestep_ids), dim=1)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs)

        if getattr(self.model, "_hf_peft_config_loaded", False):
            # When using PEFT + gradient checkpointing + Trainer we need to make sure the input has requires_grad=True
            # we do it also on PEFT: https://github.com/huggingface/peft/blob/85013987aa82aa1af3da1236b6902556ce3e483e/src/peft/peft_model.py#L334
            # When training with PEFT, only LoRA layers will have requires grad set to True, but the output of frozen layers need to propagate
            # the gradients to make sure the gradient flows.
            self.enable_input_require_grads()

    def gradient_checkpointing_disable(self):
        super().gradient_checkpointing_disable()

        if getattr(self.model, "_hf_peft_config_loaded", False):
            self.disable_input_require_grads()

    def get_input_embeddings(self):
        return self.model.patch_embedding

    def _get_negative_prompt_embeddings(self):
        model_name = self.config.text_encoder_model_id or self.config.model_id
        tokenizer = AutoTokenizer.from_pretrained(model_name, subfolder="tokenizer")
        text_encoder = UMT5EncoderModel.from_pretrained(
            model_name, subfolder="text_encoder"
        )

        with torch.no_grad():
            inputs = tokenizer(
                self.config.cfg_negative_prompt,
                truncation=True,
                max_length=self.config.text_max_sequence_length,
                return_tensors="pt",
            )
            negative_embeddings = text_encoder(
                **inputs.to(text_encoder.device)
            ).last_hidden_state

            padding_shape = list(negative_embeddings.shape)
            padding_shape[1] = self.config.text_max_sequence_length - padding_shape[1]
            negative_embeddings = torch.cat(
                (
                    negative_embeddings,
                    negative_embeddings.new_zeros(padding_shape),
                ),
                dim=1,
            )
        return negative_embeddings
