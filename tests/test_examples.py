"""The bundled examples are complete: every image exists, and every action uses the training prompt format."""

import os

from PIL import Image

from pan.inference import DEFAULT_EXAMPLE, load_examples


def test_examples_are_complete():
    examples = load_examples()
    assert DEFAULT_EXAMPLE in examples and len(examples) == 5
    for name, (image, actions) in examples.items():
        assert os.path.exists(image), name
        Image.open(image).convert("RGB")
        assert actions, name
        for a in actions:
            assert a.startswith("FPS-20 "), (name, a)


def test_data_sample_is_complete():
    import json

    from pan.inference import REPO_ROOT

    folder = os.path.join(REPO_ROOT, "examples", "data_sample")
    with open(os.path.join(folder, "captions.jsonl")) as f:
        entries = [json.loads(line) for line in f if line.strip()]
    assert len(entries) == 1
    for e in entries:
        assert os.path.exists(os.path.join(folder, e["video_path"]))
        assert e["caption"].startswith("FPS-")
