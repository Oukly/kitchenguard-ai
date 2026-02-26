# KitchenGuard AI

KitchenGuard is a computer-vision project for reviewing recorded kitchen video.
It has three paths:

- Track a staged object moving from a source zone to a preparation zone.
- Track a hand and flag possible overlap with a configured food region.
- Detect and temporarily track `hand`, `utensil`, and `food_container`.

The contact demo uses MediaPipe landmarks and a padded outline around the hand.
It compares that outline with a fixed polygon around the food and waits for the
overlap to persist before creating a review event.

The learned detector is separate from that decision. Its boxes can be drawn on
the video, but they do not change the existing MediaPipe contact events.

## Setup

The project uses Python 3.14 and [`uv`](https://docs.astral.sh/uv/).

```text
uv sync --all-groups
```

The MediaPipe model is not stored in Git. Download it once:

```text
mkdir -p models
curl -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task -o models/hand_landmarker.task
```

The contact command checks that file against
[`models/hand_landmarker.json`](models/hand_landmarker.json).

## Run the hand–food demo

Use a fixed-camera recording and a config whose dimensions and food polygon
match that video:

```text
uv run python -m kitchenguard.contact_cli \
  --input /path/to/video.mov \
  --config configs/contact_demo.json \
  --model models/hand_landmarker.task \
  --output runs/contact_demo
```

Each run writes an annotated video, `events.jsonl`, `run_summary.json`, and
evidence clips. `review` means the 2D hand outline stayed over the configured
region long enough. `unclear` means visibility or tracking was lost while a
possible overlap was still being evaluated.

## Run learned detection

After training a checkpoint and exporting its matching manifest:

```text
uv run python -m kitchenguard.learned_cli \
  --input /path/to/video.mov \
  --model models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --tracker bytetrack \
  --output runs/learned_demo
```

This writes `annotated.mp4`, `detections.jsonl`, `tracks.jsonl`, and
`run_summary.json`.

To draw the learned objects on the contact demo, add `--object-model`,
`--object-manifest`, and `--show-object-tracks` to the contact command. The
contact-event JSON stays unchanged.

## Current status

The original zone and hand-contact demos are working. The ML extension now has
dataset tools, local AI-assisted labeling, YOLO26 training/export commands,
PyTorch and ONNX inference, ByteTrack, tracking metrics, parity checks, and a
small C++ ONNX runner.

Python 3.14, MPS training, ONNX export, Python inference, C++ inference, and
Python/C++ parity have passed. The selected detector was trained on 1,125 Open
Images examples plus 180 frames from the training videos. On target validation,
hand recall improved from 73.7% with public data alone to 84.2% after
adaptation. The frozen model and threshold are in `models/kitchenguard_yolo26n.json`;
the large model files stay outside Git.

The only intentionally unfinished evaluation is the new blind video. It must be
recorded after this model freeze so it remains genuinely unseen.

The code map and exact experiment commands are in
[`docs/architecture.md`](docs/architecture.md).

## Tests

```text
uv run pytest -q
uv run ruff check .
uv run pyright

cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

The current Python suite has 98 tests. The repository is licensed under
AGPL-3.0-only.

## Limits

KitchenGuard measures overlap in a 2D image. It does not prove physical contact,
detect contamination, decide whether someone did something wrong, or determine
whether a hand is bare or gloved. The camera and configured regions must stay
fixed.

This is a recorded-video review tool, not an automatic safety or compliance
decision.
