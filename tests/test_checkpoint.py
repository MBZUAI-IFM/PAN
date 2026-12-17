"""Checks for `pan inspect-checkpoint` (header-only, no GPU).

Uses a tiny synthetic checkpoint with PAN's tensor names; if PAN_CHECKPOINT
points to a real checkpoint directory it is inspected as well.
"""

import json
import os
import struct

import pytest

from pan.checkpoint import inspect_checkpoint


def write_fake_checkpoint(path, names, config=None):
    os.makedirs(path, exist_ok=True)
    header, offset = {}, 0
    for n in names:
        header[n] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    blob = json.dumps(header).encode()
    with open(os.path.join(path, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)
    json.dump(config or {"vlm_query_length": 256}, open(os.path.join(path, "config.json"), "w"))


def pan_names(num_blocks=2, with_vlm_branch=True):
    names = ["vlm.visual.patch_embed.proj.weight", "vlm.language_model.layers.0.mlp.up_proj.weight"]
    if with_vlm_branch:
        names += ["vlm.query_embedding.weight", "model.vlm_proj.weight", "model.vlm_proj.bias"]
        names += [f"model.vlm_condition_embedder.linear_{i}.{p}" for i in (1, 2) for p in ("weight", "bias")]
    for b in range(num_blocks):
        names += [f"model.blocks.{b}.attn1.to_q.weight", f"model.blocks.{b}.attn2.to_q.weight",
                  f"model.blocks.{b}.ffn.net.2.weight"]
        if with_vlm_branch:
            names += [f"model.blocks.{b}.attn3.to_q.weight", f"model.blocks.{b}.vlm_attn_linear.weight"]
    return names


def test_complete_checkpoint_passes(tmp_path):
    write_fake_checkpoint(tmp_path, pan_names())
    r = inspect_checkpoint(str(tmp_path))
    assert r["ok"] and r["num_decoder_blocks"] == 2


def test_checkpoint_without_vlm_branch_fails(tmp_path):
    # e.g. a Stage-1 (decoder-only) checkpoint
    write_fake_checkpoint(tmp_path, pan_names(with_vlm_branch=False))
    r = inspect_checkpoint(str(tmp_path))
    assert not r["ok"]
    missing = {c["component"] for c in r["components"] if not c["ok"]}
    assert any("query embeddings" in m for m in missing) and any("attn3" in m for m in missing)


def test_attn3_missing_in_one_block_fails(tmp_path):
    names = [n for n in pan_names() if n != "model.blocks.1.attn3.to_q.weight"]
    write_fake_checkpoint(tmp_path, names)
    assert not inspect_checkpoint(str(tmp_path))["ok"]


@pytest.mark.skipif(not os.environ.get("PAN_CHECKPOINT"), reason="set PAN_CHECKPOINT to inspect a real checkpoint")
def test_real_checkpoint():
    r = inspect_checkpoint(os.environ["PAN_CHECKPOINT"])
    assert r["ok"]
    assert r["num_decoder_blocks"] == 40
    assert r["query_embedding_shape"] == [256, 3584]
    assert r["config"]["vlm_query_length"] == 256 and r["config"]["vlm_fuse"] == "linear"
