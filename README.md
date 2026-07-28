# KitchenGuard AI

KitchenGuard reviews recorded kitchen video for possible hand contact with a
detected food-container region.

The contact pipeline uses MediaPipe hand landmarks to make a padded hand proxy
and the trained YOLO detector to make tracked food-container regions. Persistent
2D overlap creates a review event and evidence clip. Learned hand and utensil
detections remain explanatory overlays; tracked `food_container` boxes define
the monitored regions.

## Setup

Python 3.14 and [`uv`](https://docs.astral.sh/uv/) are required.

```bash
uv sync --all-groups
mkdir -p models
curl -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task \
  -o models/hand_landmarker.task
```

## Run it

Hand-contact review:

```bash
uv run python -m kitchenguard.contact_cli \
  --input /path/to/video.mov \
  --config configs/contact_demo.json \
  --model models/hand_landmarker.task \
  --object-model models/kitchenguard_yolo26n.onnx \
  --object-manifest models/kitchenguard_yolo26n.json \
  --output runs/contact_demo
```

Learned detection and tracking:

```bash
uv run python -m kitchenguard.learned_cli \
  --input /path/to/video.mov \
  --model models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --tracker bytetrack \
  --output runs/learned_demo
```

Runs produce an annotated video plus JSONL detections or events and a summary.
Contact runs also create evidence clips.

## Project status

The contact demo, trained YOLO detector, tracking, ONNX export, Python/C++
inference, parity checks, and benchmarks are working. The remaining evaluation
step is a newly recorded blind test video.

Run the checks with:

```bash
uv run pytest -q
uv run ruff check .
uv run pyright
```

More details and experiment results are in
[`docs/architecture.md`](docs/architecture.md).

KitchenGuard only measures 2D overlap with a detected rectangular
food-container region. That box is not food segmentation, and the event does
not prove physical contact or contamination or make a safety/compliance
decision.
