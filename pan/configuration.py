from typing import Literal
from transformers import PretrainedConfig


class PanWanConfig(PretrainedConfig):
    def __init__(
        self,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        model_subfolder: str | None = "transformer",
        text_encoder_model_id: str | None = None,
        scheduler_shift: float = 3.0,
        num_train_timesteps: int = 1000,
        denoising_chunk_size: int | None = 3,
        denoising_chunk_count: int = 4,
        condition_frame_count: int | None = None,
        random_timestep: bool = False,
        uniform_timestep: bool = False,
        lora_rank: int | None = None,
        cfg_dropout_ratio: float | None = None,
        cfg_negative_prompt: str = "",
        cfg_random_init: bool = False,
        cfg_learnable_negative_prompt: bool = False,
        text_max_sequence_length: int = 512,
        history_timestep: int = 0,
        causal: bool = False,
        one_prompt_per_frame: bool | None = None,
        bootstrap_training: bool = False,
        vlm_model_name_or_path: str | None = None,
        vlm_query_length: int = 64,
        vlm_history_limit: int = 10,
        vlm_freeze: bool = True,
        vlm_fuse: Literal["alpha_scalar", "linear"] = "alpha_scalar",
        **kwargs
    ):
        super().__init__(**kwargs)

        self.model_id = model_id
        self.model_subfolder = model_subfolder
        self.text_encoder_model_id = text_encoder_model_id

        self.scheduler_shift = scheduler_shift
        self.num_train_timesteps = num_train_timesteps
        if (denoising_chunk_size is None) == (condition_frame_count is None):
            raise ValueError(
                "Must specify either denoising_chunk_size or condition_frame_count."
            )

        self.denoising_chunk_size = denoising_chunk_size
        self.denoising_chunk_count = denoising_chunk_count
        self.condition_frame_count = condition_frame_count

        if random_timestep and uniform_timestep:
            raise ValueError(
                "Cannot set random_timestep and uniform_timestep at the same time."
            )

        self.random_timestep = random_timestep
        self.uniform_timestep = uniform_timestep
        self.lora_rank = lora_rank
        self.cfg_dropout_ratio = cfg_dropout_ratio
        self.cfg_negative_prompt = cfg_negative_prompt
        self.cfg_random_init = cfg_random_init
        self.cfg_learnable_negative_prompt = cfg_learnable_negative_prompt
        self.text_max_sequence_length = text_max_sequence_length
        self.history_timestep = history_timestep
        self.causal = causal

        if one_prompt_per_frame is None:
            one_prompt_per_frame = causal

        self.one_prompt_per_frame = one_prompt_per_frame
        self.bootstrap_training = bootstrap_training

        self.vlm_model_name_or_path = vlm_model_name_or_path
        self.vlm_query_length = vlm_query_length
        self.vlm_history_limit = vlm_history_limit
        self.vlm_freeze = vlm_freeze
        self.vlm_fuse = vlm_fuse
