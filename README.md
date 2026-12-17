# PAN: A World Model for General, Actionable, and Long-Horizon World Simulation

Reference implementation of the PAN world model: the model architecture, the
inference routine (Causal Swin-DPM rollout), and a data sample, as described in
the paper ([arXiv:2511.09057](https://arxiv.org/abs/2511.09057)). Evaluation
uses the separate WR-Arena suite: <https://github.com/MBZUAI-IFM/WR-Arena>.

Given one initial frame and a sequence of natural-language actions, PAN rolls
out a video, one 40-frame chunk per action, conditioning each step on the
history of observations and actions.

## What is in this repository

| Paper component | Where |
|---|---|
| Vision encoder *h* and autoregressive backbone *f* (Qwen2.5-VL-7B, plus 256 learned query embeddings) | `pan/qwen2_5_vl_model_patch.py` |
| Video diffusion decoder *g* (Wan2.1-T2V-14B with an added `attn3` cross-attention and zero-initialised fusion in every block) | `pan/wan_model_patch.py`, `pan/xdit_context_parallel.py` |
| Full GLP model and weight loading | `pan/model.py`, `pan/configuration.py` |
| Causal Swin-DPM rollout (sliding window, chunk-wise noise levels, conditioning frame) | `pan/swin_dpm.py`, `pan/inference.py` |
| Flow-matching noise schedule | `pan/flow_match_scheduler.py` |
| Data sample: one training video–text pair | `examples/data_sample/` |
| Example inputs: initial observations and action sequences | `examples/presets/` |
| Model configuration used for Stage-2 training | `configs/pan.yaml` |
| Evaluation (WR-Arena) | external: <https://github.com/MBZUAI-IFM/WR-Arena> |

[docs/architecture.md](docs/architecture.md) maps each equation and design choice in
the paper to the lines that implement it.

## Quick start

Requirements: Linux, one NVIDIA GPU with **more than 80 GB** of memory (e.g.,
H200), CUDA 12.8 driver, about 300 GB of free disk while setting up (200 GB once
the downloaded zip is deleted). Full details:
[docs/environment.md](docs/environment.md).

```bash
conda create -n pan python=3.13 -y && conda activate pan
conda install -c conda-forge ffmpeg -y
pip install -e .
pip install flash-attn==2.8.3 --no-build-isolation

# Download and unpack the checkpoint (see "Model weights" below), then check that
# it holds every component (reads headers only, no GPU):
pan inspect-checkpoint /path/to/pan-checkpoint

# Roll out the default example (one action, ~5 min on one H200):
pan rollout --checkpoint /path/to/pan-checkpoint --output demo.mp4
```

All options and multi-action rollouts: [docs/usage.md](docs/usage.md).

## Examples

`examples/presets/` holds five initial observations, each with a sequence of
actions (`examples.json`). Run one with `pan rollout --checkpoint ... --example NAME`.

| Example | Actions | Initial image |
|---|---|---|
| `rare_1_box_falls` (default) | 1 | Dashcam, highway; a box falls off a truck |
| `rare_2_doors_open` | 1 | Driver's view; a truck's rear doors swing open |
| `rare_3_rock_crash` | 1 | Driver's view, foggy mountain road; a rock hits the car ahead |
| `mars_arm_deploy_self_inspection` | 3 | Mars rover hazard camera; the arm deploys and retracts |
| `cook_grilled_cheese_sandwich` | 6 | Pan on a gas stove; step-by-step recipe |

The rover and cooking images are small (about 355×205) and are upscaled to
832×480, so their rollouts start slightly blurry.

## Model weights

The checkpoint is a single zip file:

| File | Contents | Size |
|---|---|---|
| [`pan-checkpoint.zip`](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/mingkai_deng_mbzuai_ac_ae/cQrhsyBpINGVSKuhfITaLg6fEgUD2WqXoONDWlUTV71qvAJnTA) | Decoder (Wan2.1-14B + PAN layers), 256 query embeddings, Qwen2.5-VL-7B (frozen, unchanged) | 95 GB |

SHA-256 of the zip:
`8b3f58c2c7d861bc966dc9575076cd490ace617b037ab4b156936ca9b118052a`

1. **Download** `pan-checkpoint.zip`, either from the link above in a browser or
   directly on the GPU machine:

   ```bash
   curl -L -C - -c cookies.txt -b cookies.txt -o pan-checkpoint.zip \
       "https://mbzuaiac-my.sharepoint.com/:u:/g/personal/mingkai_deng_mbzuai_ac_ae/cQrhsyBpINGVSKuhfITaLg6fEgUD2WqXoONDWlUTV71qvAJnTA?download=1"
   ```

   No account is needed. If the download is interrupted, run the same command
   again to resume it.
2. **Check and unpack** it:

   ```bash
   sha256sum pan-checkpoint.zip        # must match the value above
   unzip pan-checkpoint.zip            # creates pan-checkpoint/ (95 GB)
   # without unzip: python -m zipfile -e pan-checkpoint.zip .
   (cd pan-checkpoint && sha256sum -c SHA256SUMS)
   rm pan-checkpoint.zip               # optional, frees 95 GB
   ```

3. **Use** the folder: `pan inspect-checkpoint pan-checkpoint` lists the
   parameters of each component, and `pan rollout --checkpoint pan-checkpoint`
   runs the model.

## Tests

```bash
pip install -e ".[test]"
pytest -m "not gpu"            # ~10 s on CPU: rollout schedule, chat template, checkpoint checks
PAN_CHECKPOINT=/path/to/pan-checkpoint pytest -m gpu   # ~5 min on one >80 GB GPU
```

`tests/test_swin_dpm.py` checks the rollout against the schedule in the paper
(21-latent window, previous chunk exactly half a denoising pass ahead of the new
one, conditioning-frame noise level).

## Citation

```bibtex
@misc{panteam2026panworldmodelgeneral,
  title         = {PAN: A World Model for General, Actionable, and Long-Horizon World Simulation},
  author        = {PAN Team and Zihan Liu and Yi Gu and Mingkai Deng and Guangyi Liu and Zeyu Feng and Qiyue Gao and Yiyan Hu and Benhao Huang and Yichi Yang and Kun Zhou and Jiannan Xiang and Zhiting Hu and Zhengzhong Liu and Eric P. Xing},
  year          = {2026},
  eprint        = {2511.09057},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2511.09057}
}
```

## License

See [LICENSE](LICENSE). Third-party code and models are listed in [NOTICE](NOTICE).
