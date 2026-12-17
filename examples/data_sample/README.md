# Data sample

One video–text pair in the format used to train PAN (paper: Methods,
"Training data"; Supplementary Information §3).

| File | Contents |
|---|---|
| `test-video-1.mp4` | 81 frames (about 4 s at 20 fps), 832×480 |
| `captions.jsonl` | One JSON object per clip: `id`, `video_path` (relative to this folder), `caption` |

The caption describes what changes in the clip (motion and events) rather than
the static scene. In training it serves as the action that drives the
transition. It starts with an `FPS-<n>` tag giving the clip's frame rate, which the
training data pipeline adds to every caption.

The training set (8 million such pairs from YouTube-8M and YT-Temporal-180M)
is not redistributed; the source videos are available from the original
datasets.

To roll out PAN from this clip, using its first frame and its caption as the
action:

```bash
pan rollout --checkpoint /path/to/pan-checkpoint \
    --frame examples/data_sample/test-video-1.mp4 \
    --prompts "$(python -c 'import json; print(json.loads(open("examples/data_sample/captions.jsonl").readline())["caption"])')" \
    --output data_sample.mp4
```
