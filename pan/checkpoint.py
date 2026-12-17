"""Inspect a PAN checkpoint without loading it onto a GPU.

Reads only the safetensors header (tensor names, shapes, dtypes) and
config.json, and checks that every GLP component the paper describes is
present: the Qwen2.5-VL vision encoder and language backbone, the 256 query
embeddings, the VLM-to-DiT projection, and the added `attn3` cross-attention
with its fusion layer in every decoder block.
"""

import hashlib
import json
import os
import re
import struct
from collections import defaultdict
from typing import Dict, List, Tuple

# (description, tensor-name regex, expected count of matching tensors or None)
COMPONENTS: List[Tuple[str, str, object]] = [
    ("Vision encoder h (Qwen2.5-VL vision tower, frozen)", r"^vlm\.visual\.", None),
    ("Backbone f (Qwen2.5-VL language model, frozen)", r"^vlm\.language_model\.", None),
    ("Backbone f: 256 learnable query embeddings", r"^vlm\.query_embedding\.weight$", 1),
    ("Decoder g: VLM-to-DiT projection (vlm_proj)", r"^model\.vlm_proj\.", 2),
    ("Decoder g: world-state embedder (vlm_condition_embedder)", r"^model\.vlm_condition_embedder\.", 4),
    ("Decoder g: added cross-attention attn3 (all blocks)", r"^model\.blocks\.\d+\.attn3\.", None),
    ("Decoder g: zero-initialised fusion vlm_attn_linear (all blocks)", r"^model\.blocks\.\d+\.vlm_attn_linear\.", None),
    ("Decoder g: Wan2.1 DiT self/text attention + FFN", r"^model\.blocks\.\d+\.(attn1|attn2|ffn)\.", None),
]


def read_safetensors_header(path: str) -> Dict[str, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def find_weight_files(checkpoint_dir: str) -> List[str]:
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        files = sorted(set(json.load(open(index))["weight_map"].values()))
        return [os.path.join(checkpoint_dir, f) for f in files]
    single = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.exists(single):
        return [single]
    raise FileNotFoundError(f"No model.safetensors(.index.json) in {checkpoint_dir}")


def sha256sum(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def inspect_checkpoint(checkpoint_dir: str, with_sha256: bool = False) -> dict:
    config = json.load(open(os.path.join(checkpoint_dir, "config.json")))
    tensors: Dict[str, dict] = {}
    files = find_weight_files(checkpoint_dir)
    for path in files:
        tensors.update(read_safetensors_header(path))

    def numel(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    num_blocks = len({m.group(1) for k in tensors for m in [re.match(r"^model\.blocks\.(\d+)\.", k)] if m})
    report = {"checkpoint": os.path.abspath(checkpoint_dir), "num_tensors": len(tensors),
              "num_params": sum(numel(t["shape"]) for t in tensors.values()),
              "dtypes": sorted({t["dtype"] for t in tensors.values()}),
              "num_decoder_blocks": num_blocks, "components": [], "ok": True}
    for desc, pattern, expected in COMPONENTS:
        keys = [k for k in tensors if re.search(pattern, k)]
        blocks = {re.match(r"^model\.blocks\.(\d+)\.", k).group(1) for k in keys if k.startswith("model.blocks.")}
        ok = len(keys) > 0 and (expected is None or len(keys) == expected)
        if "all blocks" in desc:
            ok = ok and len(blocks) == num_blocks
        report["ok"] &= ok
        report["components"].append({
            "component": desc, "tensors": len(keys),
            "params": sum(numel(tensors[k]["shape"]) for k in keys),
            "blocks": len(blocks) if blocks else None, "ok": ok,
        })
    qe = tensors.get("vlm.query_embedding.weight")
    report["query_embedding_shape"] = qe["shape"] if qe else None
    report["config"] = {k: config.get(k) for k in (
        "denoising_chunk_size", "denoising_chunk_count", "history_timestep", "causal",
        "vlm_model_name_or_path", "vlm_query_length", "vlm_query_token_id",
        "vlm_history_limit", "vlm_fuse", "vlm_freeze", "one_prompt_per_frame")}
    if with_sha256:
        report["sha256"] = {os.path.basename(p): sha256sum(p) for p in files}
    return report


def format_report(r: dict) -> str:
    lines = [f"Checkpoint: {r['checkpoint']}",
             f"Tensors: {r['num_tensors']}   Parameters: {r['num_params'] / 1e9:.2f}B   dtypes: {', '.join(r['dtypes'])}",
             f"Decoder blocks: {r['num_decoder_blocks']}   query_embedding: {r['query_embedding_shape']}", ""]
    for c in r["components"]:
        blocks = f", {c['blocks']} blocks" if c["blocks"] else ""
        lines.append(f"  [{'OK' if c['ok'] else 'MISSING'}] {c['component']}: "
                     f"{c['tensors']} tensors, {c['params'] / 1e6:.1f}M params{blocks}")
    lines += ["", "Config:"] + [f"  {k}: {v}" for k, v in r["config"].items()]
    if "sha256" in r:
        lines += ["", "SHA-256:"] + [f"  {v}  {k}" for k, v in r["sha256"].items()]
    lines += ["", "All GLP components present." if r["ok"] else "Some components are missing."]
    return "\n".join(lines)
