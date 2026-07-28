# Architecture

This is the technical map for KitchenGuard: what runs, why the pipelines are
separate, where data and model contracts live, and how to reproduce the ML
experiments.

## System boundaries

KitchenGuard processes recorded video. It does not run a live camera or make an
automatic compliance decision.

There are three pipelines:

1. An HSV demo that tracks a staged object between configured zones.
2. A contact pipeline that combines a MediaPipe hand proxy with dynamically
   tracked learned `food_container` regions.
3. A standalone learned detector pipeline for `hand`, `utensil`, and
   `food_container`, followed by temporary object tracking.

In a contact run, tracked `food_container` boxes define the monitored regions
and therefore affect events. Learned `hand` and `utensil` detections remain
explanatory overlays; MediaPipe landmarks remain the source of hand geometry.

## Code map

```text
src/kitchenguard/
├── cli.py                       HSV zone command
├── pipeline.py                  HSV video loop
├── contact_cli.py               MediaPipe contact command
├── contact_pipeline.py          fused hand/container contact video loop
├── food_container_region.py     dynamic region deduplication and continuity
├── hand_landmarker.py           MediaPipe adapter and model validation
├── hand_geometry.py             landmarks, hand proxy, overlap, fingertips
├── contact_engine.py            contact timing and uncertainty state machine
├── learned_cli.py               learned detection and tracking command
├── learned_pipeline.py          learned recorded-video loop and JSONL outputs
├── learned_detector.py          PyTorch, ONNX, and COCO-baseline adapters
├── learned_preprocessing.py     shared NMS-free preprocessing and decoding
├── learned_tracker.py           class-aware centroid and ByteTrack wrappers
├── model_manifest.py            immutable deployment and checksum contract
├── dataset_cli.py               Open Images acquisition and video sampling
├── ml_dataset.py                mappings, manifests, audit flags, split checks
├── autolabel_cli.py             local Grounding DINO labeling command
├── autolabel.py                 prompt mapping, filtering, YOLO labels, previews
├── ml_cli.py                    train, evaluate, and export commands
├── detection_evaluation.py      three-class detection metrics
├── tracking_evaluation.py       HOTA, IDF1, switches, fragments, recall
├── parity_cli.py                order-independent runtime parity check
├── benchmark_cli.py             Python runtime benchmark
├── tracker.py                   original anonymous centroid tracker
├── clip_buffer.py               contact evidence buffering
├── run_output.py                safe output-path preparation
└── types.py                     shared immutable records

cpp/
├── CMakeLists.txt
├── setup_onnxruntime.sh         pinned archive URL and SHA-256
├── include/
├── src/                         C++17 ONNX Runtime video runner
└── tests/                       preprocessing and decode CTest

configs/ml_phase.yaml            dataset, model, and experiment contract
configs/target_video_splits.json fixed whole-video split and source hashes
artifacts/                       committed raw compatibility results
```

Images, recordings, datasets, weights, ONNX files, C++ dependencies, and run
outputs are ignored by Git. Their IDs, splits, provenance, settings, and hashes
are tracked.

## Existing contact path

For every frame:

```text
BGR frame
  → contiguous RGB MediaPipe input
  → 21 normalized landmarks
  → clipped pixel landmarks
  → padded convex-hull hand mask
  → temporary hand centroid track
  + YOLO food-container detections
  → class-aware object tracking
  → duplicate suppression, stabilization, and region continuity
  → hand/container overlap and fingertip membership per track pair
  → pairwise ContactEventEngine
  → annotations, JSON event, and evidence clip
```

The hand mask, not its display contour, is the source of truth for overlap:

```text
area(hand proxy AND detected container box) / area(hand proxy)
```

Container boxes must be continuously visible for 0.25 seconds before they are
eligible. Same-frame duplicates at IoU 0.90 or greater collapse into one
region. A missing established region retains its last box for at most 0.75
seconds, but contact timing is suspended until it is detected again.

The state machine owns one candidate per hand/container pair. Persistent
confirmed overlap emits `review`; hand or region ambiguity, expired continuity,
or video end during a candidate emits `unclear`. An emitted pair is consumed so
it cannot create duplicate events.

The MediaPipe task binary is checked against
`models/hand_landmarker.json` before a run starts.

## Learned model contract

The deployment taxonomy is fixed:

| ID | Class | Meaning |
|---:|---|---|
| 0 | `hand` | Human hand |
| 1 | `utensil` | Fork, spoon, knife, or kitchen knife |
| 2 | `food_container` | Plate, bowl, mixing bowl, or serving tray |

YOLO26n uses its default one-to-one, end-to-end head throughout training,
validation, export, Python inference, and C++ inference:

- input: static `1 × 3 × 640 × 640`, FP32;
- output: `1 × 300 × 6`;
- row: `[x1, y1, x2, y2, score, class_id]`;
- no NMS;
- opset 17 for ONNX.

`ModelManifest` records the classes, input dimensions, RGB/NCHW normalization,
letterbox padding color, confidence threshold, output shape, license, dataset
hash, and both PyTorch and ONNX hashes. Python validates the correct hash from
the model suffix. The C++ runner validates the ONNX hash before creating a
session.

Both ONNX runtimes use the same preprocessing:

1. aspect-preserving resize;
2. centered padding with `(114, 114, 114)`;
3. BGR to RGB;
4. `float32` and `[0,1]`;
5. HWC to contiguous NCHW;
6. box mapping back through the recorded scale and padding.

`parity_cli` matches results by frame, class, and best box IoU rather than
assuming equally scored detections have the same row order.

## Dataset design

Open Images mappings are pinned in `ml_dataset.py` and
`configs/ml_phase.yaml`. The acquisition code:

- streams official annotation and metadata CSV files;
- selects a seeded, balanced subset;
- preserves official train, validation, and test membership;
- retains CC BY 2.0 attribution listed by Open Images;
- writes YOLO labels and content hashes;
- marks every selected image as requiring manual audit.

Hard negatives are selected from bottle, perfume, cosmetics, phone, cup, mug,
vase, and empty-surface candidates only when the imported annotations contain
no target box. They still require visual review because a missing annotation
does not prove that a target object is absent.

Target footage uses whole videos as the split unit:

| Role | Videos | Candidate frames |
|---|---|---:|
| Adaptation training | 5659, 5660, 5661, 5664 | 140 total |
| Target validation | 5665 | 35 |
| Staged held-out case study | 5662 | 20 |
| Showcase | 5666 | 18 |

These candidates have already been extracted under the ignored
`data/ml_dataset/candidates/` directory. Their original video hashes and roles
are committed in `configs/target_video_splits.json`; the portable timestamps and
frame hashes are in `artifacts/target_frame_candidates.json`.

`dataset_cli validate` rejects unreadable images, missing or malformed labels,
invalid boxes, duplicate image content, and one source-video stem appearing in
more than one split.

## Dataset workflow

Acquire each official Open Images split separately. The 2.15 GB train annotation
CSV and 608 MB attribution CSV should be downloaded with resume support first:

```text
mkdir -p data/open_images/cache
curl -L --retry 5 --continue-at - \
  --output data/open_images/cache/oidv6-train-annotations-bbox.csv \
  https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv

curl -L --retry 5 --continue-at - \
  --output data/open_images/cache/train-images-boxable-with-rotation.csv \
  https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv

uv run python -m kitchenguard.dataset_cli open-images \
  --annotations data/open_images/cache/oidv6-train-annotations-bbox.csv \
  --metadata data/open_images/cache/train-images-boxable-with-rotation.csv \
  --split train \
  --per-class-images 250 \
  --hard-negative-images 80 \
  --output data/open_images
```

Use the corresponding validation and test URLs in `configs/ml_phase.yaml` for
those splits.

Target-frame boxes can be generated locally instead of drawn from scratch:

```text
uv run python -m kitchenguard.autolabel_cli \
  --images data/ml_dataset/annotation_upload/adaptation_train \
  --output data/ml_dataset/autolabeled/adaptation_train \
  --split train \
  --device mps
```

The command uses the Apache-2.0 Grounding DINO Tiny model and writes YOLO labels,
a dataset YAML file, a JSON report, and 12-frame review sheets. It prompts for
hands, forks, spoons, knives, plates, and bowls. Perfume and cosmetic bottles are
explicit hard negatives used to suppress overlapping false utensil/container
boxes. Images are processed locally; the output is still marked as requiring
human review.

Review the contact sheets for missed objects and wrong boxes instead of drawing
every box. Imported Open Images positives and hard negatives also need this
audit. Generate the public-data review sheets with:

```text
uv run python -m kitchenguard.dataset_cli review-pages \
  --dataset data/open_images \
  --split train \
  --output data/open_images/review
```

The initial 120 Open Images hard-negative candidates were also checked with
Grounding DINO. It flagged 99 images containing a possible target object; those
files were moved to `data/open_images/quarantine/` instead of deleted. The 21
remaining negatives were visually checked.

CVAT's YOLO export can be merged with the AI-assisted labels without discarding
classes that were not reviewed. In the showcase export, `hand` and
`food_container` are human-reviewed while `utensil` remains an AI proposal:

```text
uv run python -m kitchenguard.dataset_cli merge-reviewed \
  --base data/ml_dataset/autolabeled/showcase \
  --reviewed-zip "data/ml_dataset/annotated show case.zip" \
  --split test \
  --output data/ml_dataset/showcase_reviewed
```

After the public-only experiment, one improvement round added 40 nonduplicate
frames—10 from each adaptation-training video. The reviewed result contains 180
target training frames total. No validation, held-out, or showcase frames are
included in training.

Build separate dataset roots for:

- Open Images only;
- Open Images plus adaptation-training frames.

Do not put 5662, 5665, or 5666 into training. Run:

```text
uv run python -m kitchenguard.dataset_cli assemble \
  --public data/open_images \
  --output data/ml_dataset/public_only

uv run python -m kitchenguard.dataset_cli assemble \
  --public data/open_images \
  --additional-train data/ml_dataset/autolabeled/adaptation_improved \
  --output data/ml_dataset/adapted_improved

uv run python -m kitchenguard.dataset_cli validate \
  --dataset data/ml_dataset/adapted_improved
```

The manifests begin with `manual_audit_complete: false`. Change that only after
the review is actually finished.

## Detector experiments

Experiment 0 is the unchanged COCO YOLO26n model. COCO maps fork, knife, spoon,
and bowl into the KitchenGuard taxonomy, but has no hand or plate class. Those
are reported as taxonomy gaps:

```text
uv run python -m kitchenguard.ml_cli evaluate \
  --dataset data/ml_dataset/open_images \
  --split validation \
  --coco-baseline \
  --device mps \
  --output artifacts/generated/experiment_0.json
```

Train public-data and adapted models with the same seed and settings:

```text
uv run python -m kitchenguard.ml_cli train \
  --data data/ml_dataset/public_only/dataset.yaml \
  --model yolo26n.pt \
  --name experiment_1_public \
  --output runs/training

uv run python -m kitchenguard.ml_cli train \
  --data data/ml_dataset/adapted/dataset.yaml \
  --model yolo26n.pt \
  --name experiment_2_adapted \
  --output runs/training
```

Training uses 640-pixel input, MPS, at most 100 epochs, patience 20, seed 2026,
train-only augmentation, and the NMS-free head. Checkpoint selection uses
validation data only.

After Experiment 1, classify false positives, false negatives, and missed
intervals. Add at most 300 targeted public images and 40 additional frames from
the four adaptation videos, audit them, and retrain once. Preserve both dataset
manifests and both result sets.

Select the deployment checkpoint by target-validation macro recall. Within one
percentage point, prefer lower false positives per minute; if still tied,
prefer lower p95 inference latency. mAP50 and mAP50–95 remain descriptive.

## Export and recorded-video inference

Freeze the confidence threshold on target validation, then export:

```text
uv run python -m kitchenguard.ml_cli export \
  --checkpoint runs/training/experiment_2_adapted/weights/best.pt \
  --data data/ml_dataset/adapted/dataset.yaml \
  --dataset-manifest data/ml_dataset/adapted/manifest.json \
  --model-output models/kitchenguard_yolo26n.onnx \
  --manifest-output models/kitchenguard_yolo26n.json \
  --confidence-threshold 0.25
```

The `0.25` above is an example; use the frozen validation result.

Run learned detection and tracking:

```text
uv run python -m kitchenguard.learned_cli \
  --input video.mov \
  --model models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --tracker bytetrack \
  --output runs/learned_demo
```

The pipeline writes one detection row and one tracking row per input frame.
Tracking is class-aware, so identities are never associated across classes.

## Tracking case study

Annotate persistent identities at about 5 FPS in 5662, 5665, and 5666. Ground
truth uses:

```json
{"frame_index":0,"tracks":[{"track_id":1,"class_id":0,"box":[10,20,50,80]}]}
```

Evaluate centroid and ByteTrack outputs generated from the same recorded
detections:

```text
uv run python -m kitchenguard.tracking_case_study_cli \
  --ground-truth data/annotations/IMG_5662_tracks.jsonl \
  --predictions runs/learned_5662/tracks.jsonl \
  --output artifacts/generated/tracking_5662.json
```

The report includes HOTA, IDF1, ID switches, fragmentation, track recall, and
MOTA, overall and per class. It is explicitly labeled a staged case study, not
a general MOT benchmark.

ByteTrack should become the default only if it reduces identity errors or
fragmentation without materially lowering track recall.

## C++ runner and parity

Download the pinned ONNX Runtime 1.28.0 macOS ARM64 archive and build:

```text
./cpp/setup_onnxruntime.sh
cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

Run normal video inference:

```text
cpp/build/kg_onnx_runner \
  --model models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --input video.mov \
  --output runs/cpp_demo
```

For the planned benchmark:

```text
cpp/build/kg_onnx_runner \
  --model models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --input benchmark.mov \
  --output runs/cpp_benchmark \
  --frames 500 \
  --warmup-frames 30 \
  --runs 5
```

The C++ runner writes an annotated video, detection JSONL, and raw/summary timing
JSON for decode, preprocessing, inference, postprocessing, detector total, and
end-to-end latency, plus FPS and peak resident memory.

Compare any two runtime outputs:

```text
uv run python -m kitchenguard.parity_cli \
  --reference runs/python_onnx/detections.jsonl \
  --candidate runs/cpp_demo/detections.jsonl \
  --output artifacts/generated/python_cpp_parity.json
```

The default gate is identical classes, score difference at most `1e-4`, and box
IoU at least `0.99`.

## Runtime benchmarks

Python benchmarking uses the same 500 decoded frames, 30 warm-up frames, and
five runs:

```text
uv run python -m kitchenguard.benchmark_cli \
  --input benchmark.mov \
  --pt models/kitchenguard_yolo26n.pt \
  --onnx models/kitchenguard_yolo26n.onnx \
  --manifest models/kitchenguard_yolo26n.json \
  --output artifacts/generated/python_benchmarks.json
```

This runs PyTorch CPU, PyTorch MPS, and Python ONNX Runtime CPU. Combine it with
the C++ timing JSON; do not claim a speedup or real-time rate until the frozen
model has been measured.

## Detector-driven showcase

Run the fused contact path:

```text
uv run python -m kitchenguard.contact_cli \
  --input data/fixtures/contact_showcase_5666.mp4 \
  --config configs/contact_showcase.json \
  --model models/hand_landmarker.task \
  --output runs/contact_showcase_learned \
  --object-model models/kitchenguard_yolo26n.onnx \
  --object-manifest models/kitchenguard_yolo26n.json
```

The named acceptance check is: label the hand, fork, and plate/bowl; do not give
the perfume bottle a KitchenGuard class; derive the monitored region from the
plate/bowl track; emit one hand/container review event; and produce no contact
event from fork or perfume motion.

The resulting event means that a hand proxy persistently overlapped a detected
rectangular food-container region in 2D. The box is not a food segmentation and
the event is not proof of physical contact.

## Freeze and blind video

Before recording the blind 20–30 second video, freeze and hash:

- dataset manifest;
- checkpoint;
- model head and class map;
- confidence threshold;
- tracker configuration;
- ONNX file;
- Python and C++ preprocessing.

Record a different fixed-camera setup with one food container, one fork, one
perfume or cosmetic bottle, direct hand motion, fork-only contact, near motion,
and perfume contact. Hash the original before inference. Run the frozen Python
and C++ paths once and publish the results without tuning.

Until that happens, `configs/target_video_splits.json` deliberately records the
blind test as `not_recorded`.

## Current verified state

The selected detector is Experiment 2: Open Images plus 180 frames from the four
adaptation-training videos. Its threshold is `0.25`.

| Evaluation | Public-only hand recall | Adapted hand recall |
|---|---:|---:|
| Target validation (5665) | 73.7% | 84.2% |
| Staged held-out (5662) | 0% | 100% |
| Showcase (5666) | 11.1% | 44.4% |

These are staged case-study measurements from small, correlated recordings.
The target-validation split contains no utensil instances, so utensil is not
included in its macro recall. Both trained experiments produced one false
positive on that split. The adapted checkpoint was selected because its
represented-class macro recall was 90.7%, compared with 86.8% for public-only.

PyTorch and ONNX parity passed on 179 public-validation images and all 407
frames of the target-validation video. On the latter, the maximum score
difference was `0.00001681` and the minimum box IoU was `1.0`. Python and C++
ONNX inference also matched exactly on a fixed lossless frame. Compressed MOV
decoding is kept outside that C++ parity claim because the Python wheel and
native OpenCV build can decode the same compressed frame slightly differently.

The 500-frame, 30-warm-up, five-run Apple M3 Pro measurements were:

| Runtime | FPS | End-to-end p50 | End-to-end p95 | Peak RSS |
|---|---:|---:|---:|---:|
| PyTorch CPU | 15.72 | 63.41 ms | 66.93 ms | 398.0 MB |
| PyTorch MPS | 66.18 | 14.91 ms | 16.33 ms | 564.1 MB |
| Python ONNX Runtime CPU | 48.74 | 20.02 ms | 24.20 ms | 649.7 MB |
| C++ ONNX Runtime CPU | 46.02 | 21.01 ms | 25.38 ms | 182.8 MB |

C++ did not produce a speedup over Python ONNX on this machine, but used much
less resident memory. Raw metrics, parity reports, hashes, and the selection
decision are under `artifacts/experiments/`.

The new blind recording remains intentionally incomplete. It must be captured
after this freeze and run once without retraining or threshold changes.

## Claim boundary

The project reports 2D configured-region overlap for human review. It does not
prove contact, detect food itself, reason about utensil contact, classify bare
versus gloved hands, detect contamination, establish wrongdoing, or determine
compliance. Detection and tracking results from these recordings are staged
case studies, not broad kitchen accuracy claims.
