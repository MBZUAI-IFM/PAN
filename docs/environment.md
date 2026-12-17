# Environment

## Tested configuration

Every number in this repository was measured on this setup.

| Component | Version |
|---|---|
| OS | Ubuntu 22.04.5 LTS (Linux 5.15) |
| GPU | 1× NVIDIA H200 (141 GB) |
| NVIDIA driver | 595.91.07 (CUDA 12.8 runtime via PyTorch wheels) |
| Python | 3.13.11 |
| PyTorch | 2.8.0+cu128 |
| flash-attn | 2.8.3 |
| transformers / diffusers / peft | 4.52.4 / 0.33.1 / 0.15.2 |
| xfuser / yunchang | 0.4.3.post3 / 0.6.3.post1 |
| ffmpeg | 7.1 (conda-forge) |

The full pin list is in `requirements.txt` and `pyproject.toml`.

## Hardware

* **GPU memory:** peak 74.2 GiB (one action) to 75.6 GiB (three actions) at
  832×480. A GPU with more than 80 GB is required; 80 GB cards (A100/H100 80 GB)
  leave too little headroom and are not supported by this release.
* **Disk:** ~80 GB for Wan2.1-T2V-14B-Diffusers, ~16 GB for
  Qwen2.5-VL-7B-Instruct, 95 GB for the unpacked PAN checkpoint, plus another
  95 GB for the downloaded zip until it is unpacked and deleted.

## Installation

```bash
conda create -n pan python=3.13 -y
conda activate pan
conda install -c conda-forge ffmpeg -y        # needed by mediapy to read and write video
pip install -e .                               # installs the pinned dependencies and the `pan` command
pip install flash-attn==2.8.3 --no-build-isolation
```

flash-attn is installed last because it compiles against the installed PyTorch.

Check the installation (no GPU needed):

```bash
pytest -m "not gpu"
```

## Base models

The PAN checkpoint stores every weight the model uses, including the frozen
Qwen2.5-VL backbone. Two public models are still needed, and are downloaded on
first use. Their model definitions are built from them, and the PAN checkpoint
then overwrites every weight they contain:

| Model | Used for | Revision tested |
|---|---|---|
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | VAE, UMT5 text encoder and tokenizer (used as is); DiT definition (weights replaced) | `38ec498cb3208fb688890f8cc7e94ede2cbd7f68` |
| `Qwen/Qwen2.5-VL-7B-Instruct` | Processor (tokenizer, image preprocessing); model definition (weights replaced) | any; the checkpoint's copy matches the public weights bit for bit |

To use local copies (for example on an offline cluster), download them once and
pass `--base-model` and `--vlm-model`:

```bash
huggingface-cli download Wan-AI/Wan2.1-T2V-14B-Diffusers \
    --revision 38ec498cb3208fb688890f8cc7e94ede2cbd7f68 --local-dir models/wan2.1-t2v-14b
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/qwen2.5-vl-7b
```

## Common problems

| Symptom | Cause and fix |
|---|---|
| Reading the input video fails with an error about ffmpeg | ffmpeg is not on `PATH`. Install it with conda as above, or with your OS package manager. |
| CUDA out-of-memory error while the model moves to the GPU | The GPU has less than ~80 GB free. Check `nvidia-smi` for other processes. |
| flash-attn import error mentioning an undefined symbol | flash-attn was built against a different PyTorch. Reinstall it with `--no-build-isolation` after PyTorch. |
| Start-up fails or hangs when another job runs on the same node | The single-GPU process group uses `MASTER_PORT=29500` by default. Set `MASTER_PORT` to a free port. |
