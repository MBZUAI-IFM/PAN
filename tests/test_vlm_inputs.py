"""Checks the multi-turn chat template fed to the Qwen2.5-VL backbone.

Paper (Methods; SI "Input template for the VLM"): alternating <user> turns
(observation + action) and <assistant> turns (256 query embeddings), with the
history truncated to the most recent rounds. Needs only the Qwen2.5-VL
*processor* (tokenizer + image processor, no model weights): set
PAN_VLM_MODEL to a local Qwen2.5-VL-7B-Instruct directory, or allow a
download of Qwen/Qwen2.5-VL-7B-Instruct's processor files.
"""

import os

import numpy as np
import pytest
import torch
from PIL import Image

from pan.inference import build_vlm_inputs, build_vlm_processor

QUERY_LEN = 256


@pytest.fixture(scope="module")
def processor():
    src = os.environ.get("PAN_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
    try:
        proc, query_token_id = build_vlm_processor(src, QUERY_LEN)
    except Exception as e:  # offline and no local copy
        pytest.skip(f"Qwen2.5-VL processor unavailable: {e}")
    return proc, query_token_id


def frame(v):
    return Image.fromarray(np.full((56, 56, 3), v, dtype=np.uint8))


def clip(v, n=8):
    return np.full((n, 56, 56, 3), v, dtype=np.uint8)


def build(proc, captions, clips, history_limit=3):
    return build_vlm_inputs(frame(0), captions, clips, proc, QUERY_LEN, history_limit,
                            window_size=21, chunk_size=10, device="cpu")


def test_query_token_id_matches_checkpoint(processor):
    _, query_token_id = processor
    assert query_token_id == 151665  # vlm_query_token_id in the released config.json


def test_one_block_of_query_tokens_per_round(processor):
    proc, qid = processor
    for rounds in (1, 2, 3):
        caps = [f"FPS-20 action {i}" for i in range(rounds)]
        clips = [clip(i + 1) for i in range(rounds - 1)] + [None]
        inp = build(proc, caps, clips)
        n_query = int(((inp["input_ids"] >= qid) & (inp["input_ids"] < qid + QUERY_LEN)).sum())
        assert n_query == rounds * QUERY_LEN


def test_prompt_index_maps_window_frames_to_rounds(processor):
    proc, _ = processor
    inp = build(proc, ["a0"], [None])
    assert inp["prompt_index"].tolist() == [[0] * 21]
    inp = build(proc, ["a0", "a1", "a2"], [clip(1), clip(2), None])
    # 11 frames (conditioning frame + previous chunk) -> previous round, 10 -> current round
    assert inp["prompt_index"].tolist() == [[1] * 11 + [2] * 10]


def test_history_is_truncated_to_limit(processor):
    proc, qid = processor
    caps = [f"a{i}" for i in range(6)]
    clips = [clip(i + 1) for i in range(5)] + [None]
    inp = build(proc, caps, clips, history_limit=3)
    n_query = int(((inp["input_ids"] >= qid) & (inp["input_ids"] < qid + QUERY_LEN)).sum())
    assert n_query == 3 * QUERY_LEN
    assert inp["prompt_index"].max().item() == 2
