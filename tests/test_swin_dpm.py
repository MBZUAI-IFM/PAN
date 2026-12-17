"""CPU checks that the rollout follows the Causal Swin-DPM schedule in the paper.

Runs the window bookkeeping of pan/swin_dpm.py for several rounds with tiny
dummy tensors; the "denoiser" only advances timestep indices. No GPU, no weights.
"""

import torch

from pan import swin_dpm

T = 20  # inference denoising steps (default --denoising-total-steps)
CHUNK = 10  # denoising_chunk_size
HALF = T // 2  # steps_per_chunk = T / denoising_chunk_count
C, H, W, L, D = 2, 1, 1, 3, 4  # dummy latent / text sizes


def run_rounds(num_rounds):
    """Returns, per round, the list of windows (latents, idx, text) seen at each step."""
    seed = torch.full((1, 1, C, H, W), -1.0)
    contexts = swin_dpm.initial_contexts(seed, torch.full((1, 1, L, D), -1.0), T)
    seen = []
    for r in range(num_rounds):
        chunk = torch.full((1, CHUNK, C, H, W), float(r))  # value = round id
        chunk_idx = torch.zeros((1, CHUNK), dtype=torch.long)
        chunk_text = torch.full((1, CHUNK, L, D), float(r))
        trajectory = []
        for step in range(T):
            window = swin_dpm.build_window(contexts[step], chunk, chunk_idx, chunk_text)
            trajectory.append(window)
            chunk_idx = (chunk_idx + 1).clip(max=T)  # one denoising step
        assert (chunk_idx == T).all()
        seen.append(trajectory)
        contexts = swin_dpm.next_round_contexts(
            contexts, trajectory, chunk, chunk_idx, chunk_text, CHUNK, HALF
        )
    return seen


def test_first_round_is_seed_plus_one_chunk():
    (round0,) = run_rounds(1)
    for step, (lat, idx, text) in enumerate(round0):
        assert lat.shape[1] == 1 + CHUNK
        assert idx[0, 0] == T  # clean conditioning frame (the seed)
        assert (idx[0, 1:] == step).all()  # new chunk starts from pure noise
        assert (text[0, 0] == -1).all() and (text[0, 1:] == 0).all()


def test_later_rounds_use_two_chunks_at_different_noise_levels():
    rounds = run_rounds(4)
    for r in range(1, 4):
        for step, (lat, idx, text) in enumerate(rounds[r]):
            if step < HALF:
                # 1 conditioning frame + previous chunk + new chunk = 21 latent frames
                assert lat.shape[1] == 1 + 2 * CHUNK
                assert idx[0, 0] == T
                # previous chunk is exactly K/2 (= T/2 steps) less noisy than the new one
                assert (idx[0, 1 : 1 + CHUNK] == step + HALF).all()
                assert (idx[0, 1 + CHUNK :] == step).all()
                # every frame keeps the action (round) it was generated for
                assert (lat[0, 1 : 1 + CHUNK] == r - 1).all() and (text[0, 1 : 1 + CHUNK] == r - 1).all()
                assert (lat[0, 1 + CHUNK :] == r).all() and (text[0, 1 + CHUNK :] == r).all()
            else:
                # previous chunk dequeued; its last frame is the conditioning frame
                assert lat.shape[1] == 1 + CHUNK
                assert idx[0, 0] == T and (lat[0, 0] == r - 1).all()
                assert (idx[0, 1:] == step).all()


def test_window_never_exceeds_training_window():
    for rnd in run_rounds(5):
        for lat, _, _ in rnd:
            assert lat.shape[1] <= 21  # "21-latent window = 1 conditioning frame + 2 chunks of 10"


def test_conditioning_frame_noise_level():
    """history_timestep=20 noises the conditioning frame to k ~= 0.058 (paper: 0.055)."""
    from pan.flow_match_scheduler import FlowMatchScheduler

    s = FlowMatchScheduler(shift=3.0, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(1000, training=True)
    k = float(s.timesteps[-20]) / 1000
    assert abs(k - 0.0577) < 1e-3
