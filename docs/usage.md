# Usage

All commands assume the environment from [environment.md](environment.md) is
active. `pan --help` lists the subcommands.

## Check a checkpoint

```bash
pan inspect-checkpoint /path/to/pan-checkpoint            # reads headers only; a few seconds, no GPU
pan inspect-checkpoint /path/to/pan-checkpoint --sha256   # also hashes the weight files (several minutes)
```

It confirms that the checkpoint contains every component of the model (vision
encoder, backbone, 256 query embeddings, projection, and the added
cross-attention and fusion layers in all 40 decoder blocks), and prints the
hyperparameters the rollout reads from `config.json`. Exit status 0 means
everything is present.

## Roll out a bundled example

```bash
pan rollout --checkpoint /path/to/pan-checkpoint --output demo.mp4
pan rollout --checkpoint /path/to/pan-checkpoint --example mars_arm_deploy_self_inspection --output mars.mp4
```

The examples are in `examples/presets/`: an initial image and a list of actions
each, listed in `examples.json`. Without `--example` or `--frame`, `pan rollout`
runs `rare_1_box_falls`, which has one action, so the output has 41 frames: the
initial frame plus one 40-frame chunk. Passing `--prompts` together with
`--example` replaces the example's actions.

## Roll out your own actions

```bash
pan rollout \
    --checkpoint /path/to/pan-checkpoint \
    --frame my_scene.png \
    --prompts \
        "FPS-20 The robot arm reaches toward the red cup." \
        "FPS-20 The robot arm lifts the red cup and moves it to the left." \
        "FPS-20 The robot arm places the cup on the tray." \
    --output rollout.mp4
```

* `--frame` takes an image or a video; for a video, the first frame is used. It
  is resized and centre-cropped to `--width`×`--height` (default 832×480).
* Each `--prompts` entry is one action and produces one 40-frame chunk, so N
  actions give 1 + 40·N frames.
* Start every action with `FPS-<n> `, as in training. It tells the model the
  frame rate of the motion it should generate. `--fps` only sets the frame rate
  written into the output file.
* Describe what should happen in the scene, as in `examples/presets/examples.json`:
  who or what moves, how, and what the camera does.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint` | none | PAN checkpoint directory. Without it, a randomly initialised model is built from `--config-yaml` (smoke test only). |
| `--example` | `rare_1_box_falls` when `--frame` is not given | Bundled example to run (initial image and actions). |
| `--frame` | none | Initial observation (image or video). Requires `--prompts`. |
| `--prompts` | the example's actions | One action per chunk. |
| `--output` | `generated.mp4` | Output video path. |
| `--base-model` | `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Hugging Face id or local path of Wan2.1-T2V-14B-Diffusers. |
| `--vlm-model` | the checkpoint's `vlm_model_name_or_path` | Hugging Face id or local path of Qwen2.5-VL-7B-Instruct. |
| `--denoising-total-steps` | 20 | Denoising steps per chunk (*K* in the paper). Must be divisible by the chunk count (2). |
| `--guidance-scale` | 4.0 | Classifier-free guidance scale. |
| `--seed` | 42 | Random seed. |
| `--negative-prompt` | English translation of Wan2.1's default negative prompt (see `pan rollout --help`) | Text for the unconditional branch of classifier-free guidance. |
| `--height`, `--width` | 480, 832 | Output resolution (the training resolution). |
| `--fps` | 20 | Frame rate written into the output file. |
| `--first-frame-caption` | first action | Text conditioning for the initial frame. |
| `--window-size` | 21 | Latent frames in the denoising window. Keep the default: it is 1 conditioning frame plus 2 chunks of 10, the training window. |

Model hyperparameters (chunk size, chunk count, conditioning-frame noise level,
history limit, query length, fusion type) come from the checkpoint's
`config.json` and cannot be changed from the command line.

## What happens during a rollout

1. The initial frame is encoded by the Wan VAE into one latent frame.
2. For each action, the Qwen2.5-VL backbone reads the history as a multi-turn
   chat. The first user turn is the initial frame and the first action; each
   assistant turn is 256 query tokens; each later user turn is the clip
   generated in the previous round (as a video) followed by the next action.
   Only the most recent `vlm_history_limit` rounds are kept; when older rounds
   are dropped, the chat opens with the first frame of the earliest kept clip.
   The query-token outputs are the latent world state that conditions the
   decoder.
3. The decoder denoises a new chunk of 10 latent frames (40 video frames) over
   `--denoising-total-steps` steps. During the first half of the steps, the
   previous chunk stays in the window, half a denoising pass ahead of the new
   one (Causal Swin-DPM). The last frame of the previous chunk, lightly noised,
   is the conditioning frame.
4. The finished chunk is decoded by the VAE and appended to the video.

[architecture.md](architecture.md) points to the code for each step.

## Expected outputs

One H200, 20 steps, the released checkpoint:

| Run | Frames | Wall time | Peak GPU memory |
|---|---|---|---|
| Default example (1 action) | 41 | ~5 min | 74.2 GiB |
| 3 actions | 121 | ~10 min | 75.6 GiB |

The same command with the same seed on the same software stack reproduces the
output frame for frame. Different GPUs or library versions can change the
sampled video, because the sampler is sensitive to small numerical
differences.

## Evaluation

Quantitative evaluation (action simulation fidelity, long-horizon forecasting,
simulative planning) uses WR-Arena: <https://github.com/MBZUAI-IFM/WR-Arena>.
Generate rollouts with `pan rollout` in the layout described there, then run its
scorers.
