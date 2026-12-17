"""Window bookkeeping for Causal Swin-DPM rollouts (paper: Methods, "Causal
Swin-DPM"; Supplementary Information, "Causal Swin-DPM" and "Conditioning
Frame and Noise Augmentation").

A rollout appends one chunk of `chunk_size` pure-noise latent frames per
action and denoises it over all `T` inference steps. The latent frames in
front of the new chunk (its *context*) depend on the step:

* first T/2 steps of a round (after the first round): the window is
  [1 clean conditioning frame, previous chunk, new chunk] = 1 + 10 + 10 = 21
  frames, and the previous chunk is replayed at the noise level it had half
  a denoising pass (T/2 steps) later in its own round, i.e. it is always one
  noise band ahead of the new chunk, as in training;
* last T/2 steps: the window is [1 clean conditioning frame, new chunk].

The conditioning frame is the last frame of the previously dequeued chunk
(the seed latent in the first round). Every latent frame carries the text
embedding of the action (round) it belongs to.

These helpers only move tensors around; the denoising itself is done by the
caller. They are exercised without a GPU or weights in tests/test_swin_dpm.py.
"""

from typing import List, Tuple

import torch

# (latents (b, f, c, h, w), timestep indices (b, f), per-frame text (b, f, L, D))
Window = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def initial_contexts(
    seed_latents: torch.Tensor, seed_text: torch.Tensor, total_steps: int
) -> List[Window]:
    """Contexts for the first round: the clean seed latent at every step.

    seed_latents: (b, 1, c, h, w); seed_text: (b, 1, L, D).
    """
    b = seed_latents.shape[0]
    clean = torch.full(
        (b, seed_latents.shape[1]), total_steps, device=seed_latents.device, dtype=torch.long
    )
    return [(seed_latents, clean, seed_text)] * total_steps


def build_window(
    context: Window, chunk: torch.Tensor, chunk_idx: torch.Tensor, chunk_text: torch.Tensor
) -> Window:
    """Append the chunk being generated behind its context for one denoising step."""
    ctx_latents, ctx_idx, ctx_text = context
    return (
        torch.cat([ctx_latents, chunk], dim=1),
        torch.cat([ctx_idx, chunk_idx], dim=1),
        torch.cat([ctx_text, chunk_text], dim=1),
    )


def next_round_contexts(
    contexts: List[Window],
    trajectory: List[Window],
    chunk: torch.Tensor,
    chunk_idx: torch.Tensor,
    chunk_text: torch.Tensor,
    chunk_size: int,
    steps_per_chunk: int,
) -> List[Window]:
    """Contexts for the next round once the current chunk is fully denoised.

    trajectory[i] is the window used at step i of the current round (before
    that step's update), so trajectory[i + steps_per_chunk] holds the current
    chunk one noise band ahead of a chunk that starts at step i. After those
    steps the context is the clean tail: the window with the oldest
    `chunk_size` frames dequeued, i.e. the last frame of the finished chunk.
    """
    last_latents, last_idx, last_text = contexts[-1]
    clean_tail = (
        torch.cat([last_latents, chunk], dim=1)[:, chunk_size:],
        torch.cat([last_idx, chunk_idx], dim=1)[:, chunk_size:],
        torch.cat([last_text, chunk_text], dim=1)[:, chunk_size:],
    )
    return trajectory[steps_per_chunk:] + [clean_tail] * steps_per_chunk
