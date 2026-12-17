"""End-to-end GPU smoke test: one action from the bundled example.

Skipped unless PAN_CHECKPOINT is set and a CUDA GPU is available. Needs a GPU
with more than 80 GB of memory. Base models come from Hugging Face unless
PAN_BASE_MODEL / PAN_VLM_MODEL point to local copies. Takes ~5 min on one H200.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not os.environ.get("PAN_CHECKPOINT"), reason="set PAN_CHECKPOINT")
def test_single_action_rollout(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    import mediapy

    out = tmp_path / "rollout.mp4"
    cmd = [sys.executable, "-m", "pan", "rollout", "--checkpoint", os.environ["PAN_CHECKPOINT"],
           "--output", str(out)]
    if os.environ.get("PAN_BASE_MODEL"):
        cmd += ["--base-model", os.environ["PAN_BASE_MODEL"]]
    if os.environ.get("PAN_VLM_MODEL"):
        cmd += ["--vlm-model", os.environ["PAN_VLM_MODEL"]]
    subprocess.run(cmd, check=True)

    video = mediapy.read_video(str(out)).astype(np.float32)
    assert video.shape == (41, 480, 832, 3)  # seed frame + one 40-frame chunk
    # Generated frames are real images, not a flat colour (a failed rollout decodes to grey).
    assert min(video[i].std() for i in range(1, 41)) > 30
