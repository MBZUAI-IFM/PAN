"""End-to-end inference for the PAN world model (GLP instantiation).

Autoregressively rolls out future observations from a single initial frame
and a sequence of natural-language actions, using the Causal Swin-DPM
denoising loop. Each `--prompts` entry is one action a_t and drives
generation of one video chunk of `denoising_chunk_size` latents
(= 40 RGB frames at the standard 4x VAE temporal compression). Input
follows the multi-turn `<state, action>` chat template of the AR backbone.

Model hyperparameters (`denoising_chunk_size=10`, `denoising_chunk_count=2`,
`history_timestep=20`, `causal=true`, `vlm_fuse=linear`,
`vlm_query_length=256`, `vlm_history_limit`) are read from the checkpoint's
config.json; `configs/pan.yaml` is only used for the fresh-init smoke test.

Single-GPU usage (see docs/usage.md for all options):

    pan rollout --checkpoint /path/to/pan-checkpoint --example mars_arm_deploy_self_inspection

    pan rollout \\
        --checkpoint /path/to/pan-checkpoint \\
        --frame my_scene.png \\
        --prompts "FPS-20 <first action>" "FPS-20 <second action>" \\
        --output rollout.mp4
"""
import argparse
import copy
import html
import json
import os
from datetime import timedelta
from typing import List, Optional

import ftfy
import mediapy
import numpy as np
import regex as re
import torch
import torch.distributed as dist
import tqdm
import yaml
from PIL import Image
from diffusers import AutoencoderKLWan
from diffusers.video_processor import VideoProcessor
from einops import rearrange
from torchvision import transforms
from transformers import AutoTokenizer, UMT5EncoderModel

from . import swin_dpm


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples", "presets")
EXAMPLES_JSON = os.path.join(EXAMPLES_DIR, "examples.json")
DEFAULT_EXAMPLE = "rare_1_box_falls"
DEFAULT_CONFIG_YAML = os.path.join(REPO_ROOT, "configs", "pan.yaml")


def load_examples() -> dict:
    """Bundled examples: name -> (initial image path, list of actions)."""
    with open(EXAMPLES_JSON) as f:
        entries = json.load(f)
    return {
        e["name"]: (os.path.join(EXAMPLES_DIR, e["image"]), e["actions"]) for e in entries
    }


def load_model_config_from_yaml(yaml_path: str) -> dict:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    model_cfg = dict(cfg.get("model", {}))
    model_cfg.pop("from_pretrained", None)
    return model_cfg


def init_single_gpu_sp():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(seconds=600))

    from xfuser.core.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
    initialize_model_parallel(
        data_parallel_degree=1,
        sequence_parallel_degree=1,
        ulysses_degree=1,
    )


def prompt_clean(text: str) -> str:
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def dynamic_resize(imgs, height: int, width: int):
    iw, ih = imgs[0].size
    k = max(width / iw, height / ih)
    new_w, new_h = int(iw * k), int(ih * k)
    trans = transforms.Compose(
        [
            transforms.Resize((new_h, new_w)),
            transforms.CenterCrop((height, width)),
        ]
    )
    return [trans(img) for img in imgs]


def load_first_frame(path: str) -> Image.Image:
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        return Image.open(path).convert("RGB")
    video = mediapy.read_video(path)
    return Image.fromarray(video[0])


@torch.no_grad()
def encode_text(prompt, tokenizer, text_encoder, max_sequence_length, device, dtype):
    cleaned = [prompt_clean(prompt)]
    inputs = tokenizer(
        cleaned,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    seq_lens = inputs.attention_mask.gt(0).sum(dim=1).long()
    embeds = text_encoder(
        inputs.input_ids.to(device),
        inputs.attention_mask.to(device),
    ).last_hidden_state.to(dtype=dtype, device=device)
    embeds = [u[:v] for u, v in zip(embeds, seq_lens)]
    embeds = torch.stack(
        [
            torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            for u in embeds
        ],
        dim=0,
    )
    return embeds  # (1, max_sequence_length, text_dim)


def add_stabilizing_noise(model, latents, timesteps):
    history_timestep = model.config.history_timestep
    if history_timestep == 0:
        return latents, timesteps

    noise = torch.randn_like(latents)
    condition_timestep_indices = torch.full(
        timesteps.shape, fill_value=-history_timestep
    )
    condition_timesteps = model.noise_scheduler.timesteps[
        condition_timestep_indices
    ].to(timesteps.device)

    history_latents = model.noise_scheduler.batch_add_frame_noise(
        latents, noise, condition_timesteps
    )

    latents = torch.where(
        (timesteps == 0.0)[:, None, :, None, None], history_latents, latents
    ).to(latents)
    timesteps = torch.where(timesteps == 0.0, condition_timesteps, timesteps).to(
        timesteps
    )
    return latents, timesteps


def build_vlm_processor(vlm_model_name_or_path, query_length):
    from transformers import Qwen2_5_VLProcessor

    processor = Qwen2_5_VLProcessor.from_pretrained(vlm_model_name_or_path)
    processor.tokenizer.padding_side = "left"
    processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": [f"<|query{i}|>" for i in range(query_length)]}
    )
    query_token_id = processor.tokenizer.convert_tokens_to_ids("<|query0|>")
    return processor, query_token_id


def build_vlm_inputs(
    first_frame_pil: Image.Image,
    captions: List[str],
    rgb_clips: List[Optional[np.ndarray]],
    processor,
    query_length: int,
    history_limit: int,
    window_size: int,
    chunk_size: int,
    device,
):
    """Build Qwen2.5-VL chat-template inputs matching `VideoDataset.__getitem__`.

    `captions[i]` describes `rgb_clips[i]`. The final entry must have `None`
    for the clip, because it's the round currently being generated.

    Builds a per-frame `prompt_index` of length `window_size` that maps each
    latent frame in the diffusion window to a caption round, matching the
    training schema where the window spans two adjacent rounds:
    `[prior] * (window_size - chunk_size) + [current] * chunk_size`.
    """
    from qwen_vl_utils import process_vision_info

    assert len(captions) == len(rgb_clips) and len(captions) >= 1
    assert rgb_clips[-1] is None, "last entry is the current round; must be None"

    if len(captions) > history_limit:
        starting = len(captions) - history_limit
        captions = captions[starting:]
        rgb_clips = rgb_clips[starting:]
        if rgb_clips[0] is not None:
            # As in training (VideoDataset), the conversation opens with the
            # first frame of the earliest round that is still in the history.
            first_frame_pil = Image.fromarray(rgb_clips[0][0])

    query_text = "".join(f"<|query{i}|>" for i in range(query_length))

    messages = [
        {"role": "user", "content": [{"type": "image", "image": first_frame_pil}]}
    ]
    for caption, clip in zip(captions, rgb_clips):
        messages[-1]["content"].append({"type": "text", "text": caption})
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": query_text}]}
        )
        if clip is not None:
            video_frames = [Image.fromarray(f) for f in clip]
            messages.append(
                {"role": "user", "content": [{"type": "video", "video": video_frames}]}
            )

    batched_messages = [messages]
    text = processor.apply_chat_template(
        batched_messages, tokenize=False, add_generation_prompt=False
    )
    image_inputs, video_inputs = process_vision_info(batched_messages)
    inputs = processor(
        text=text,
        images=image_inputs,
        videos=video_inputs,
        text_kwargs={
            "padding": True,
            "return_tensors": "pt",
            "pad_to_multiple_of": 8,
        },
    )
    inputs = {
        k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()
    }

    num_rounds = len(captions)
    current_idx = num_rounds - 1
    prior_idx = max(0, num_rounds - 2)
    prior_frames = window_size - chunk_size
    prompt_index = torch.tensor(
        [[prior_idx] * prior_frames + [current_idx] * chunk_size],
        device=device,
    )
    inputs["prompt_index"] = prompt_index
    return inputs


@torch.inference_mode()
def decode_new_chunk_rgb(
    vae,
    video_processor,
    prior_latents,
    new_chunk_latents,
    latents_mean,
    latents_std,
    overlap: int = 5,
):
    """Decode a single newly-generated chunk into an (F, H, W, 3) uint8 array.

    Uses up to `overlap` prior latent frames as context for seamless boundaries,
    falling back to fewer when not enough prior frames exist yet.
    """
    effective_overlap = min(overlap, prior_latents.shape[2])
    if effective_overlap > 0:
        context = prior_latents[:, :, -effective_overlap:]
        combined = torch.cat([context, new_chunk_latents], dim=2)
        drop_frames = (effective_overlap - 1) * 4 + 1
    else:
        combined = new_chunk_latents
        drop_frames = 0

    combined = combined * latents_std + latents_mean
    decoded = vae.decode(combined.to(vae.device).to(vae.dtype)).sample
    if drop_frames > 0:
        decoded = decoded[:, :, drop_frames:]

    rgb = video_processor.postprocess_video(decoded.cpu())[0]
    rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
    return rgb


def chunked_decode(vae, latents, chunk_size=81, overlap=5):
    length = latents.shape[2]
    results = []
    for i in tqdm.trange(overlap, length, chunk_size - overlap, desc="final decode"):
        start = i - overlap
        end = min(start + chunk_size, length)
        with torch.inference_mode():
            decoded = vae.decode(latents[:, :, start:end].to(vae.device)).sample
        if start != 0:
            overlap_frames = (overlap - 1) * 4 + 1
            decoded = decoded[:, :, overlap_frames:]
        results.append(decoded.cpu())
    return torch.cat(results, dim=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pan rollout",
        description="Roll out PAN from an initial frame and a sequence of natural-language actions.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="PAN model checkpoint dir (HF PreTrainedModel format); if omitted, a fresh model is built from --config-yaml",
    )
    parser.add_argument(
        "--config-yaml",
        default=DEFAULT_CONFIG_YAML,
        help="YAML whose `model:` section defines the PAN model config when --checkpoint is not set",
    )
    parser.add_argument(
        "--frame",
        default=None,
        help="initial observation: an image, or a video whose first frame is used",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="one natural-language action per chunk to generate",
    )
    parser.add_argument(
        "--example",
        default=None,
        help=f"run a bundled example from examples/presets/examples.json (default when "
        f"--frame is not given: {DEFAULT_EXAMPLE})",
    )
    parser.add_argument("--output", default="generated.mp4")
    parser.add_argument(
        "--base-model",
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        help="Wan2.1-T2V-14B-Diffusers source (HF id or local path): VAE, T5 and tokenizer, plus the DiT definition whose weights the checkpoint replaces",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="Qwen2.5-VL-7B-Instruct source (HF id or local path) for both the frozen VLM weights and its processor; overrides the path recorded in the checkpoint/yaml config",
    )
    parser.add_argument("--window-size", type=int, default=21)
    parser.add_argument("--denoising-total-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--negative-prompt",
        default=(
            "Bright tones, overexposed, static, blurred details, subtitles, style, "
            "works, paintings, images, static, overall gray, worst quality, low quality, "
            "JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn "
            "hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused "
            "fingers, still picture, messy background, three legs, many people in the "
            "background, walking backwards"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--first-frame-caption",
        default=None,
        help="caption used as T5 conditioning for the seed latent frame (default: the first --prompts entry)",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.example is None and args.frame is None:
        args.example = DEFAULT_EXAMPLE
    if args.example is not None:
        examples = load_examples()
        if args.example not in examples:
            parser.error(f"unknown --example {args.example!r}; choose from {sorted(examples)}")
        if args.frame is not None:
            parser.error("--example and --frame cannot be combined")
        args.frame, example_actions = examples[args.example]
        if args.prompts is None:
            args.prompts = example_actions
        print(f"Example {args.example!r}: {args.frame}, {len(args.prompts)} action(s)")
    elif args.prompts is None:
        parser.error("--prompts is required with --frame")

    init_single_gpu_sp()
    torch.manual_seed(args.seed)

    # The VAE's bf16 conv3d hits CUDNN_STATUS_NOT_INITIALIZED on this env's
    # cuDNN build; falling back to the non-cuDNN implementation works fine.
    torch.backends.cudnn.enabled = False

    device = "cuda"
    dtype = torch.bfloat16

    from .configuration import PanWanConfig
    from .model import PanWanModel

    if args.checkpoint:
        loaded_config = PanWanConfig.from_pretrained(args.checkpoint)
    else:
        yaml_model_cfg = load_model_config_from_yaml(args.config_yaml)
        # The yaml's model_id typically points to a private merged checkpoint.
        # When building fresh, fall back to a public Wan base (with the
        # standard "transformer" subfolder layout).
        yaml_model_cfg["model_id"] = args.base_model
        yaml_model_cfg["model_subfolder"] = "transformer"
        if args.vlm_model:
            yaml_model_cfg["vlm_model_name_or_path"] = args.vlm_model
        print(
            f"No --checkpoint; building a fresh PAN model from {args.config_yaml} "
            f"(decoder source: {args.base_model})"
        )
        loaded_config = PanWanConfig(**yaml_model_cfg)

    base_model_id = args.base_model or loaded_config.model_id
    vlm_model_id = args.vlm_model or loaded_config.vlm_model_name_or_path
    print(f"VAE/T5 source: {base_model_id}")
    print(f"VLM processor source: {vlm_model_id}")

    # Build the VLM processor up-front — the query_token_id is needed to
    # construct the PAN model from scratch.
    vlm_processor, query_token_id = build_vlm_processor(
        vlm_model_id, loaded_config.vlm_query_length
    )

    if args.checkpoint:
        print(f"Loading PAN model from {args.checkpoint}")
        # The checkpoint's config.json records training-time paths for the
        # base Wan transformer and the VLM; resolve them from the CLI instead.
        # (The base transformer only supplies the architecture config here:
        # every weight is then overwritten by the checkpoint.)
        model = PanWanModel.from_pretrained(
            args.checkpoint,
            model_id=base_model_id,
            model_subfolder="transformer",
            vlm_model_name_or_path=vlm_model_id,
        ).to(dtype=dtype, device=device)
        assert query_token_id == model.config.vlm_query_token_id, (
            f"query token id mismatch: processor={query_token_id} "
            f"model.config={model.config.vlm_query_token_id}"
        )
    else:
        loaded_config.vlm_query_token_id = query_token_id
        model = PanWanModel(loaded_config).to(dtype=dtype, device=device)

    model.eval()
    assert model.use_vlm, (
        "This script is for VLM checkpoints / configs. For a non-VLM model, "
        "remove the VLM path instead."
    )

    vae = AutoencoderKLWan.from_pretrained(base_model_id, subfolder="vae").to(
        dtype=dtype, device=device
    )
    vae.eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        base_model_id, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)
    text_encoder.eval()

    vlm_query_length = model.config.vlm_query_length
    vlm_history_limit = model.config.vlm_history_limit

    window_size = args.window_size
    denoising_total_steps = args.denoising_total_steps
    chunk_size = model.config.denoising_chunk_size
    chunk_count = model.config.denoising_chunk_count
    assert denoising_total_steps % chunk_count == 0
    steps_per_chunk = denoising_total_steps // chunk_count
    max_seq_len = model.config.text_max_sequence_length
    print(
        f"chunk_size={chunk_size}, chunk_count={chunk_count}, "
        f"steps_per_chunk={steps_per_chunk}, window_size={window_size}"
    )

    scheduler = copy.copy(model.noise_scheduler)
    scheduler.set_timesteps(denoising_total_steps)
    denoising_timesteps = torch.cat(
        (scheduler.timesteps, torch.zeros_like(scheduler.timesteps[:1]))
    ).to(device)
    T = denoising_total_steps

    assert model.config.one_prompt_per_frame, (
        "This script expects a checkpoint trained with one_prompt_per_frame=True."
    )

    def per_frame(embed: torch.Tensor, num_frames: int) -> torch.Tensor:
        """(b, L, D) text embedding -> (b, num_frames, L, D), one copy per latent frame."""
        return embed.unsqueeze(1).expand(-1, num_frames, -1, -1)

    # Seed frame -> one clean, normalized latent.
    frame_pil = load_first_frame(args.frame)
    frame_pil = dynamic_resize([frame_pil], args.height, args.width)[0]
    print(f"Seed frame: {frame_pil.size}")

    video_processor = VideoProcessor(vae_scale_factor=8)
    video_tensor = video_processor.preprocess_video([frame_pil]).to(
        device=device, dtype=dtype
    )
    latents_mean = (
        torch.tensor(vae.config.latents_mean)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(video_tensor.device, video_tensor.dtype)
    )
    latents_std = (
        torch.tensor(vae.config.latents_std)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(video_tensor.device, video_tensor.dtype)
    )
    with torch.inference_mode():
        seed_latent = vae.encode(video_tensor).latent_dist.mode()
        seed_latent = (seed_latent - latents_mean) / latents_std  # (1, z, 1, h_lat, w_lat)

    negative_embed = encode_text(
        args.negative_prompt, tokenizer, text_encoder, max_seq_len, device, dtype
    )
    seed_caption = args.first_frame_caption or args.prompts[0]
    seed_embed = encode_text(seed_caption, tokenizer, text_encoder, max_seq_len, device, dtype)

    # ------------------------------------------------------------------
    # Causal Swin-DPM rollout.
    #
    # Every round appends one chunk of `chunk_size` pure-noise latents and
    # denoises it over all T steps. The frames in front of it ("context")
    # are taken, per step, from the previous round's trajectory, shifted by
    # T / chunk_count steps: for the first half of the round the previous
    # chunk is still partially noisy (it sits one noise band behind the new
    # chunk, giving the 11-history + 10-current window of training); for the
    # second half the context is the last clean latent frame. Every latent
    # frame keeps the T5 embedding of the round (action) it belongs to.
    #
    # `contexts[i]` = (latents (b,f,c,h,w), timestep indices (b,f),
    #                  per-frame text (b,f,L,D)) used in front of the new
    #                  chunk at denoising step i of the current round.
    # ------------------------------------------------------------------
    seed_bfchw = rearrange(seed_latent, "b c f h w -> b f c h w").to(dtype)
    contexts = swin_dpm.initial_contexts(seed_bfchw, per_frame(seed_embed, 1), T)

    _, _, z_dim, h_lat, w_lat = seed_bfchw.shape
    all_latents_bcfhw = seed_latent.clone()  # clean latents so far (decode context)
    generated_latents_bcfhw = []
    round_captions: List[str] = []
    round_rgb_clips: List[np.ndarray] = []

    with torch.inference_mode():
        for round_idx, prompt in enumerate(tqdm.tqdm(args.prompts, desc="Rounds")):
            chunk_text = per_frame(
                encode_text(prompt, tokenizer, text_encoder, max_seq_len, device, dtype),
                chunk_size,
            )
            chunk = torch.randn(
                (1, chunk_size, z_dim, h_lat, w_lat), device=device, dtype=dtype
            )
            chunk_idx = torch.zeros((1, chunk_size), device=device, dtype=torch.long)

            # VLM conditioning: history of (caption, generated clip) rounds
            # plus the current action. prompt_index is built for a full window
            # and right-aligned to the current window length below.
            vlm_inputs = build_vlm_inputs(
                frame_pil,
                round_captions + [prompt],
                round_rgb_clips + [None],
                vlm_processor,
                vlm_query_length,
                vlm_history_limit,
                window_size,
                chunk_size,
                device,
            )
            vlm_hidden_by_len = {}

            trajectory = []
            for step in tqdm.trange(T, desc=f"Round {round_idx + 1} denoising", leave=False):
                latents, timestep_indices, text = swin_dpm.build_window(
                    contexts[step], chunk, chunk_idx, chunk_text
                )
                num_frames = latents.shape[1]
                assert num_frames <= window_size
                trajectory.append((latents, timestep_indices, text))

                if num_frames not in vlm_hidden_by_len:
                    # Clone: Qwen2_5_VLQueryModel.forward overwrites the query
                    # token ids in `input_ids` in place.
                    inputs = {
                        k: (v.clone() if torch.is_tensor(v) else v)
                        for k, v in vlm_inputs.items()
                    }
                    inputs["prompt_index"] = vlm_inputs["prompt_index"][:, -num_frames:]
                    vlm_hidden_by_len[num_frames] = model.vlm(**inputs, use_cache=False).to(dtype)
                vlm_hidden = vlm_hidden_by_len[num_frames]

                diffusion_inputs = rearrange(latents, "b f c h w -> b c f h w")
                current_timesteps = denoising_timesteps[timestep_indices]
                diffusion_inputs, current_timesteps = add_stabilizing_noise(
                    model, diffusion_inputs, current_timesteps
                )

                noise_pred = model.model(
                    hidden_states=diffusion_inputs,
                    timestep=current_timesteps,
                    encoder_hidden_states=text,
                    vlm_encoder_hidden_states=vlm_hidden,
                    attention_kwargs=None,
                    return_dict=False,
                )[0]
                if args.guidance_scale > 1.0:
                    noise_uncond = model.model(
                        hidden_states=diffusion_inputs,
                        timestep=current_timesteps,
                        encoder_hidden_states=per_frame(negative_embed, num_frames),
                        vlm_encoder_hidden_states=vlm_hidden,
                        attention_kwargs=None,
                        return_dict=False,
                    )[0]
                    noise_pred = noise_uncond + args.guidance_scale * (
                        noise_pred - noise_uncond
                    )

                prev = scheduler.step_diff_noise_level(
                    noise_pred, current_timesteps, diffusion_inputs
                )
                # Only the new chunk is updated; context frames stay as given.
                chunk = rearrange(prev[:, :, -chunk_size:], "b c f h w -> b f c h w").to(dtype)
                chunk_idx = (chunk_idx + 1).clip(max=T)

            assert (chunk_idx == T).all()

            # Contexts for the next round: this round's trajectory shifted by
            # one noise band, then the last clean frame for the remaining steps.
            contexts = swin_dpm.next_round_contexts(
                contexts, trajectory, chunk, chunk_idx, chunk_text, chunk_size, steps_per_chunk
            )

            chunk_bcfhw = rearrange(chunk, "b f c h w -> b c f h w")
            generated_latents_bcfhw.append(chunk_bcfhw.cpu())

            # Decode the new chunk for the VLM history of later rounds.
            new_chunk_rgb = decode_new_chunk_rgb(
                vae,
                video_processor,
                all_latents_bcfhw,
                chunk_bcfhw,
                latents_mean,
                latents_std,
                overlap=5,
            )
            all_latents_bcfhw = torch.cat([all_latents_bcfhw, chunk_bcfhw], dim=2)
            round_captions.append(prompt)
            round_rgb_clips.append(new_chunk_rgb)

    # Final decode: seed frame followed by every generated chunk.
    all_final_latents = torch.cat([seed_latent.cpu()] + generated_latents_bcfhw, dim=2)
    latents_denorm = all_final_latents * latents_std.cpu() + latents_mean.cpu()
    print(f"Decoding final latents of shape {tuple(latents_denorm.shape)}")

    decoded = chunked_decode(vae, latents_denorm)
    video_np = video_processor.postprocess_video(decoded)[0]

    mediapy.write_video(args.output, video_np, fps=args.fps)
    print(f"Saved {video_np.shape[0]} frames to {args.output}")
    print(f"Peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def run(argv=None):
    try:
        main(argv)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run()
