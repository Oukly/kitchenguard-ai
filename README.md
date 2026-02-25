# KitchenGuard AI

KitchenGuard is a small computer-vision project for reviewing recorded kitchen
video.

It currently has two demos:

- Track a staged object moving from a source zone to a preparation zone.
- Track a hand and flag possible overlap with a configured food region.

The second demo uses MediaPipe hand landmarks. It draws a padded outline around
the hand, compares that outline with a polygon drawn around the food, and waits
for the overlap to persist before creating a review event.

This is a recorded-video prototype, not a live monitoring system.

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

The contact command checks the model against the SHA-256 and version recorded in
[`models/hand_landmarker.json`](models/hand_landmarker.json).

## Run the basic zone demo

Create the synthetic video:

```text
uv run python -m kitchenguard.synthetic_fixture --output data/fixtures/demo.mp4
```

Process it:

```text
uv run python -m kitchenguard.cli --input data/fixtures/demo.mp4 --zones configs/demo_zones.json --output runs/demo
```

## Run the hand–food demo

Use a fixed-camera recording and a config whose dimensions and food polygon
match that video:

```text
uv run python -m kitchenguard.contact_cli --input /path/to/video.mov --config configs/contact_demo.json --model models/hand_landmarker.task --output runs/contact_demo
```

Add `--overwrite` if you intentionally want to replace an existing run.

Each run writes:

```text
annotated.mp4
events.jsonl
run_summary.json
clips/
```

`review` means the temporary 2D hand outline overlapped the configured food
region for at least the configured duration. `unclear` means visibility or
temporary tracking was lost while a possible overlap was still being evaluated.

## Current status

The hand–food pipeline has been tested with four fixed-camera recordings:

- sustained hand overlap produced one `review`;
- a fork entering while the hand stayed outside produced no event;
- a detected hand moving near the food produced no event;
- losing hand visibility during a pending overlap produced one `unclear`.

A separate 1080p showcase combines the fork, an unmonitored perfume prop, and
direct hand overlap in one take. The perfume and fork captions are demo
annotations; the project does not detect or classify those objects.

For the code map, pipeline flow, and extension points, see
[`docs/architecture.md`](docs/architecture.md).

## Tests

```text
uv run pytest -q
uv run ruff check .
uv run pyright
```

The current suite has 63 tests.

## Important limitation

KitchenGuard only measures overlap in a 2D image. It does not prove physical
contact, detect contamination, decide whether someone did something wrong, or
determine whether a hand is bare or gloved. The camera and configured regions
must stay fixed.

This is a demo for generating evidence that a person can review, not an
automatic safety or compliance decision.
