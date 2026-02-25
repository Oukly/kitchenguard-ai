# Architecture

This document is the technical map for KitchenGuard. Start with the README if
you only want to run the demos. Read this when you want to understand the code
or change how detections become review events.

## What the system does

KitchenGuard processes recorded video and writes:

- an annotated MP4;
- newline-delimited JSON events;
- a measured run summary; and
- short MP4/JSON evidence pairs around each event.

There are two independent pipelines:

1. A colored-object pipeline for source-to-preparation movement.
2. A MediaPipe hand pipeline for possible overlap with one configured food
   region.

They share tracking, evidence buffering, and output preparation, but have
separate perception and event logic.

## Repository map

```text
src/kitchenguard/
├── cli.py                 source-to-preparation command
├── pipeline.py            source-to-preparation video loop
├── detector.py            HSV detector and detector protocol
├── zones.py               polygon membership
├── event_engine.py        source-to-preparation state machine
├── contact_cli.py         hand–food command
├── contact_pipeline.py    hand–food video loop and annotations
├── contact_config.py      strict contact configuration
├── hand_landmarker.py     MediaPipe adapter and model validation
├── hand_geometry.py       landmarks, proxy mask, overlap, fingertips
├── contact_engine.py      contact state machine
├── tracker.py             anonymous centroid tracking
├── clip_buffer.py         bounded pre/post-event evidence
├── run_output.py          safe output-path preparation
└── types.py               shared boxes, points, tracks, and events

configs/                   example polygons and thresholds
models/                    model manifest; task binary is ignored
tests/                     unit and end-to-end pipeline tests
runs/                      generated output; ignored by Git
```

## Source-to-preparation pipeline

`kitchenguard.cli` calls `pipeline.run_pipeline`.

For each frame:

```text
BGR frame
  → HSVColorDetector
  → bounding boxes
  → CentroidTracker
  → source/preparation polygon membership
  → EventEngine
  → annotations and evidence output
```

The HSV detector is intentionally simple. It gives the temporal pipeline
deterministic input and can be replaced behind the `Detector` protocol without
rewriting tracking or event logic.

## Hand–food pipeline

`kitchenguard.contact_cli` calls `contact_pipeline.run_contact_pipeline`.

For each frame:

```text
BGR frame
  → contiguous RGB frame
  → MediaPipe Hand Landmarker in VIDEO mode
  → 21 normalized landmarks
  → clipped pixel landmarks
  → padded convex-hull hand proxy
  → temporary tracking
  → food overlap and fingertip checks
  → ContactEventEngine
  → annotations and evidence output
```

### Landmarks and proxy geometry

`hand_landmarker.py` hides MediaPipe behind a small protocol. Tests inject a fake
implementation, so the test suite does not download or load the real model.

`hand_geometry.py`:

1. converts normalized points with `round(value * (dimension - 1))`;
2. rejects invalid or non-finite landmarks;
3. clips points to the frame;
4. fills the 21-point convex hull;
5. dilates it with an elliptical padding kernel; and
6. keeps the binary mask as the source of truth for area calculations.

Overlap is:

```text
area(hand proxy AND food region) / area(hand proxy)
```

Fingertip indices `4`, `8`, `12`, `16`, and `20` count as inside when they are
on or within the polygon boundary.

### Temporary tracking

The proxy bounding box is passed to `CentroidTracker` with the label
`hand_proxy`. IDs are short-lived and anonymous. MediaPipe handedness may be
written as a diagnostic label but is never used as identity.

The fixed-camera assumption matters here. Camera movement invalidates both the
configured polygon and distance-based tracking.

### Contact state machine

`ContactEventEngine` keeps one state per temporary track:

| State | Meaning |
|---|---|
| `IDLE` | No active possible overlap |
| `CANDIDATE` | Reliable overlap is being timed |
| `REVIEW_EMITTED` | Persistent overlap event written |
| `UNCLEAR_EMITTED` | Pending overlap ended with uncertainty |

A reliable observation enters `CANDIDATE` when overlap meets the configured
ratio or at least one fingertip is inside the food polygon.

From `CANDIDATE`:

- continuous overlap for the configured duration emits `review`;
- an early clean end returns to `IDLE`;
- lost visibility, ambiguous association, track loss, or video end emits
  `unclear`.

An emitted track is consumed for the remainder of the run to prevent duplicate
events.

## Event and evidence output

The contact event shape is:

```json
{
  "event_type": "possible_direct_hand_food_contact",
  "temporary_hand_track_id": 1,
  "food_region": "food",
  "start_time_s": 3.4,
  "end_time_s": 4.0,
  "status": "review",
  "utensil_status": "not_evaluated",
  "reason": "hand proxy persistently overlapped configured food region"
}
```

`clip_buffer.py` retains a bounded frame window. When an event is emitted, it
writes the requested pre-event frames and continues collecting post-event
frames. The companion JSON records requested and actual intervals and whether
the clip is complete.

`run_output.py` only replaces known generated files when `--overwrite` is used.
Unrelated files inside the output directory are preserved.

## Configuration

Contact configuration is validated before output writers open. Important
settings are:

- exact frame width and height;
- one named food polygon;
- MediaPipe confidence thresholds;
- hand-proxy padding;
- tracker distance, missing-frame, and ambiguity limits;
- overlap ratio and duration;
- pre/post-event clip duration.

The input video dimensions must exactly match the config. Polygons use pixel
coordinates with `x` increasing rightward and `y` downward.

## Model validation

The ignored `models/hand_landmarker.task` file is checked before every contact
run. `models/hand_landmarker.json` pins:

- the official download URL;
- expected filename;
- MediaPipe version; and
- SHA-256.

A missing, renamed, modified, or version-mismatched model stops the run before
outputs are written.

## Where to make changes

- Replace colored-object perception: implement `Detector` in `detector.py`.
- Change proxy geometry: edit and test `hand_geometry.py`.
- Change contact timing or uncertainty behavior: edit `contact_engine.py`.
- Add annotation fields: edit drawing helpers in `contact_pipeline.py`.
- Change evidence timing or writing: edit `clip_buffer.py`.
- Add configuration fields: update `contact_config.py`, its serializer, and
  validation tests together.

Run `pytest`, Ruff, and Pyright after changes. Pipeline tests use deterministic
synthetic video and fake hand landmarks, while real model/video runs remain
manual acceptance checks.

## Boundaries

The hand pipeline measures 2D overlap with a manually configured region. It does
not prove physical contact or detect food, utensils, perfume, gloves,
contamination, wrongdoing, or compliance. Version 1 supports recorded video,
one food region, and at most one detected hand.
