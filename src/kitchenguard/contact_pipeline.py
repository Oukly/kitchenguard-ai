"""Recorded-video pipeline for possible hand-container-region contact review."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TextIO, cast

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from kitchenguard.clip_buffer import EvidenceClipResult, EvidenceClipWriter
from kitchenguard.contact_config import ContactConfig, load_contact_config
from kitchenguard.contact_engine import (
    ContactEventEngine,
    ContactEventRecord,
    ContactMeasurement,
    ContinuityStatus,
    HandObservation,
)
from kitchenguard.detector import Detector
from kitchenguard.food_container_region import (
    FoodContainerRegion,
    FoodContainerRegionManager,
)
from kitchenguard.hand_geometry import (
    FINGERTIP_INDICES,
    HandProxy,
    build_hand_proxy,
    fingertips_inside_polygon,
    hand_region_overlap_ratio,
    normalized_landmarks_to_pixels,
    polygon_mask,
)
from kitchenguard.hand_landmarker import (
    HandLandmarker,
    MediaPipeHandLandmarker,
    ModelAssetMetadata,
    validate_model_asset,
)
from kitchenguard.learned_pipeline import draw_learned_objects
from kitchenguard.learned_tracker import ClassAwareByteTracker, LearnedObjectTracker
from kitchenguard.model_manifest import ModelManifest
from kitchenguard.run_output import RunPaths, prepare_output
from kitchenguard.tracker import CentroidTracker
from kitchenguard.types import Detection

DISPLAY_REVIEW_BANNER = "POSSIBLE HAND–FOOD CONTAINER REGION CONTACT — REVIEW"
_EVENT_FONT_CANDIDATES = (
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/System/Library/Fonts/Helvetica.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


@dataclass(frozen=True, slots=True)
class RenderedHand:
    observation: HandObservation
    measurements: tuple[ContactMeasurement, ...]
    proxy: HandProxy
    states: tuple[tuple[int, str], ...]
    handedness: str | None


@dataclass(frozen=True, slots=True)
class ContactPipelineRunResult:
    input_path: Path
    config_path: Path
    model_path: Path | None
    paths: RunPaths
    frames_processed: int
    video_fps: float
    video_width: int
    video_height: int
    runtime_s: float
    review_events: int
    unclear_events: int
    clip_results: tuple[EvidenceClipResult, ...]
    config: ContactConfig
    model_metadata: ModelAssetMetadata | None
    detector_model_metadata: dict[str, object]

    def to_summary_dict(self) -> dict[str, object]:
        model: dict[str, object]
        if self.model_metadata is None:
            model = {"adapter": "injected_test_double"}
        else:
            model = {
                **self.model_metadata.to_dict(),
                "path": str(self.model_path),
            }
        return {
            "event_type": "possible_direct_hand_food_container_contact",
            "input_video": str(self.input_path),
            "contact_config": str(self.config_path),
            "frames_processed": self.frames_processed,
            "video_fps": self.video_fps,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "video_duration_s": self.frames_processed / self.video_fps,
            "runtime_s": self.runtime_s,
            "review_events": self.review_events,
            "unclear_events": self.unclear_events,
            "clips_written": len(self.clip_results),
            "complete_clips": sum(result.complete for result in self.clip_results),
            "model": model,
            "contact_detector": {
                "required": True,
                "model": self.detector_model_metadata,
                "affects_contact_events": True,
                "region_source": "learned_food_container_box",
            },
            "packages": {
                "mediapipe": mp.__version__,
                "opencv": cv2.__version__,
            },
            "configuration": self.config.to_dict(),
            "outputs": {
                "annotated_video": str(self.paths.annotated_video),
                "events_jsonl": str(self.paths.events_jsonl),
                "clips_dir": str(self.paths.clips_dir),
                "run_summary": str(self.paths.run_summary),
            },
            "claim_boundary": (
                "A temporary hand proxy persistently overlapped a detected rectangular "
                "food-container region in 2D and should be reviewed; the box is not "
                "food segmentation or proof of physical contact, contamination, "
                "wrongdoing, or noncompliance."
            ),
        }


def _write_events(
    output: TextIO,
    events: list[ContactEventRecord],
) -> tuple[int, int]:
    review = 0
    unclear = 0
    for event in events:
        output.write(json.dumps(event.to_dict(), separators=(",", ":")) + "\n")
        if event.status == "review":
            review += 1
        else:
            unclear += 1
    output.flush()
    return review, unclear


def _detector_model_metadata(detector: Detector) -> dict[str, object]:
    manifest = getattr(detector, "manifest", None)
    if isinstance(manifest, ModelManifest):
        return manifest.to_dict()
    return {"adapter": "injected_test_double"}


def _draw_food_container_regions(
    frame: NDArray[np.uint8],
    regions: tuple[FoodContainerRegion, ...],
) -> NDArray[np.uint8]:
    annotated = frame.copy()
    fill = frame.copy()
    for region in regions:
        contour = np.asarray(region.polygon, dtype=np.int32)
        color = (0, 90, 220) if region.status == "temporarily_missing" else (0, 120, 255)
        cv2.fillPoly(fill, [contour], color)
    cv2.addWeighted(fill, 0.16, annotated, 0.84, 0.0, annotated)
    for region in regions:
        contour = np.asarray(region.polygon, dtype=np.int32)
        color = (0, 90, 220) if region.status == "temporarily_missing" else (0, 165, 255)
        thickness = 1 if region.status == "temporarily_missing" else 2
        cv2.polylines(annotated, [contour], True, color, thickness)
        state = (
            "TEMPORARILY MISSING"
            if region.status == "temporarily_missing"
            else "AMBIGUOUS"
            if region.status == "ambiguous"
            else "ACTIVE"
            if region.stable
            else "STABILIZING"
        )
        label = f"{state} CONTACT REGION: track {region.temporary_track_id}"
        origin = (region.box.x_min + 5, region.box.y_min + 20)
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            2,
        )
        cv2.rectangle(
            annotated,
            (origin[0] - 3, origin[1] - text_height - 4),
            (origin[0] + text_width + 3, origin[1] + baseline + 3),
            (20, 20, 20),
            thickness=-1,
        )
        cv2.putText(
            annotated,
            label,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _draw_hands(
    frame: NDArray[np.uint8],
    hands: list[RenderedHand],
) -> NDArray[np.uint8]:
    annotated = frame.copy()
    for hand in hands:
        contour = np.asarray(hand.proxy.proxy_polygon, dtype=np.int32)
        color = (
            (0, 0, 255)
            if hand.observation.continuity == "ambiguous"
            else (255, 255, 0)
        )
        cv2.polylines(annotated, [contour], True, color, 2)
        for index, point in enumerate(hand.observation.landmarks_px):
            point_color = (0, 255, 255) if index in FINGERTIP_INDICES else (255, 180, 0)
            radius = 4 if index in FINGERTIP_INDICES else 2
            cv2.circle(annotated, point, radius, point_color, thickness=-1)
        box = hand.proxy.box
        state_labels = {
            "REVIEW_EMITTED": "REVIEW",
            "UNCLEAR_EMITTED": "UNCLEAR",
        }
        states = dict(hand.states)
        pair_parts = []
        for measurement in hand.measurements:
            state = states[measurement.temporary_food_container_track_id]
            pair_parts.append(
                f"c{measurement.temporary_food_container_track_id}:"
                f"{state_labels.get(state, state)} "
                f"ov={measurement.hand_container_overlap_ratio:.3f} "
                f"tips={len(measurement.fingertips_inside)}"
            )
        label = (
            f"hand_proxy {hand.observation.temporary_track_id} | "
            f"{hand.observation.continuity}"
        )
        if pair_parts:
            label += " | " + " | ".join(pair_parts)
        if hand.handedness:
            label += f" | {hand.handedness} (diagnostic)"
        cv2.putText(
            annotated,
            label,
            (box.x_min, max(box.y_min - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


@lru_cache(maxsize=1)
def _load_event_font() -> ImageFont.FreeTypeFont:
    for font_candidate in _EVENT_FONT_CANDIDATES:
        if font_candidate.is_file():
            return ImageFont.truetype(str(font_candidate), 16)
    raise RuntimeError(
        "A Unicode TrueType font is required to render the mandated event label"
    )


def _draw_event_banner(
    frame: NDArray[np.uint8],
    events: list[ContactEventRecord],
) -> NDArray[np.uint8]:
    if not events:
        return frame
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = _load_event_font()
    for row, event in enumerate(events):
        text = (
            DISPLAY_REVIEW_BANNER
            if event.status == "review"
            else "POSSIBLE HAND–FOOD CONTAINER REGION CONTACT — UNCLEAR"
        )
        color = (255, 165, 0) if event.status == "review" else (255, 0, 0)
        y = 30 + row * 28
        draw.rectangle((8, y - 22, 638, y + 5), fill=(20, 20, 20))
        draw.text((14, y - 18), text, font=font, fill=color)
    return cast(
        "NDArray[np.uint8]",
        cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
    )


def run_contact_pipeline(
    input_path: Path,
    config_path: Path,
    model_path: Path | None,
    output_dir: Path,
    *,
    overwrite: bool = False,
    landmarker: HandLandmarker | None = None,
    object_detector: Detector | None = None,
    object_tracker: LearnedObjectTracker | None = None,
) -> ContactPipelineRunResult:
    """Run the full recorded-video contact path and write its output bundle."""
    started_at = time.perf_counter()
    config = load_contact_config(config_path)
    if object_detector is None:
        raise ValueError(
            "object_detector is required for detector-driven food-container regions"
        )
    model_metadata: ModelAssetMetadata | None = None
    owns_landmarker = landmarker is None
    if landmarker is None:
        if model_path is None:
            raise ValueError("model_path is required when no landmarker is injected")
        model_metadata = validate_model_asset(model_path)
        active_landmarker: HandLandmarker = MediaPipeHandLandmarker(
            model_path, config.hand_landmarker
        )
    else:
        active_landmarker = landmarker

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        if owns_landmarker:
            active_landmarker.close()
        raise RuntimeError(f"Could not open input video: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        if owns_landmarker:
            active_landmarker.close()
        raise RuntimeError(
            f"Input video reported invalid metadata: fps={fps}, size={width}x{height}"
        )
    if (width, height) != (config.frame_width, config.frame_height):
        capture.release()
        if owns_landmarker:
            active_landmarker.close()
        raise ValueError(
            f"Input video is {width}x{height}, but contact config requires "
            f"{config.frame_width}x{config.frame_height}"
        )
    first_readable, first_frame = capture.read()
    if not first_readable:
        capture.release()
        if owns_landmarker:
            active_landmarker.close()
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")
    typed_first_frame = cast("NDArray[np.uint8]", first_frame)

    paths = RunPaths.from_output_dir(output_dir)
    try:
        prepare_output(paths, overwrite=overwrite)
    except Exception:
        capture.release()
        if owns_landmarker:
            active_landmarker.close()
        raise

    writer = cv2.VideoWriter(
        str(paths.annotated_video),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        if owns_landmarker:
            active_landmarker.close()
        raise RuntimeError(f"Could not open MP4V video writer for: {paths.annotated_video}")

    tracker = CentroidTracker(
        max_distance_px=config.tracker.max_distance_px,
        max_missing_frames=config.tracker.max_missing_frames,
        ambiguity_margin_px=config.tracker.ambiguity_margin_px,
    )
    engine = ContactEventEngine(
        minimum_overlap_ratio=config.minimum_overlap_ratio,
        minimum_contact_duration_s=config.minimum_contact_duration_s,
    )
    active_object_tracker = (
        object_tracker
        if object_tracker is not None
        else ClassAwareByteTracker()
    )
    region_manager = FoodContainerRegionManager(
        duplicate_iou_threshold=(
            config.food_container_region.duplicate_iou_threshold
        ),
        minimum_presence_duration_s=(
            config.food_container_region.minimum_presence_duration_s
        ),
        max_missing_duration_s=(
            config.food_container_region.max_missing_duration_s
        ),
    )
    clip_writer = EvidenceClipWriter(
        output_dir=paths.clips_dir,
        fps=fps,
        frame_size=(width, height),
        pre_event_s=config.pre_event_s,
        post_event_s=config.post_event_s,
    )
    frames_processed = 0
    review_events = 0
    unclear_events = 0
    last_timestamp_ms = -1

    try:
        with paths.events_jsonl.open("w", encoding="utf-8") as events_output:
            while True:
                if frames_processed == 0:
                    typed_frame = typed_first_frame
                else:
                    readable, frame = capture.read()
                    if not readable:
                        break
                    typed_frame = cast("NDArray[np.uint8]", frame)
                timestamp_s = frames_processed / fps
                timestamp_ms = max(
                    round(frames_processed * 1000 / fps),
                    last_timestamp_ms + 1,
                )
                last_timestamp_ms = timestamp_ms
                rgb_frame = cast(
                    "NDArray[np.uint8]",
                    cv2.cvtColor(typed_frame, cv2.COLOR_BGR2RGB),
                )
                detected_hands = active_landmarker.detect(rgb_frame, timestamp_ms)
                object_detections = object_detector.detect(typed_frame)
                object_update = active_object_tracker.update(
                    object_detections,
                    frame_shape=(height, width),
                )
                object_tracks = object_update.tracked_detections
                region_update = region_manager.update(
                    object_tracks,
                    timestamp_s=timestamp_s,
                )
                proxies: list[HandProxy] = []
                for hand in detected_hands:
                    landmarks_px = normalized_landmarks_to_pixels(
                        hand.normalized_landmarks,
                        frame_width=width,
                        frame_height=height,
                    )
                    proxies.append(
                        build_hand_proxy(
                            landmarks_px,
                            frame_width=width,
                            frame_height=height,
                            padding_px=config.hand_proxy_padding_px,
                        )
                    )
                tracker_update = tracker.update(
                    [Detection(proxy.box, label="hand_proxy") for proxy in proxies]
                )
                frame_events: list[ContactEventRecord] = []
                for region_id in region_update.lost_region_ids:
                    frame_events.extend(
                        engine.mark_container_unclear(
                            region_id,
                            timestamp_s,
                            reason=(
                                "food-container region was not reacquired within "
                                "the configured grace period"
                            ),
                        )
                    )
                for track_id in tracker_update.ambiguous_track_ids:
                    frame_events.extend(
                        engine.mark_hand_unclear(
                            track_id,
                            timestamp_s,
                            reason=(
                                "temporary hand-track association became ambiguous "
                                "during overlap"
                            ),
                        )
                    )
                for track_id in tracker_update.lost_track_ids:
                    frame_events.extend(
                        engine.mark_hand_unclear(
                            track_id,
                            timestamp_s,
                            reason=(
                                "temporary hand-track continuity was lost during "
                                "possible overlap"
                            ),
                        )
                    )

                rendered_hands: list[RenderedHand] = []
                visible_track_ids: set[int] = set()
                for tracked, proxy, detected in zip(
                    tracker_update.tracked_detections, proxies, detected_hands, strict=True
                ):
                    continuity: ContinuityStatus = (
                        "ambiguous"
                        if tracked.association_status == "ambiguous"
                        else "reliable"
                    )
                    observation = HandObservation(
                        temporary_track_id=tracked.track_id,
                        timestamp_s=timestamp_s,
                        landmarks_px=proxy.landmarks_px,
                        proxy_polygon=proxy.proxy_polygon,
                        continuity=continuity,
                    )
                    measurements: list[ContactMeasurement] = []
                    states: list[tuple[int, str]] = []
                    for region in region_update.regions:
                        if not region.stable:
                            continue
                        region_mask = polygon_mask(
                            region.polygon,
                            frame_width=width,
                            frame_height=height,
                        )
                        measurement = ContactMeasurement(
                            temporary_hand_track_id=tracked.track_id,
                            temporary_food_container_track_id=(
                                region.temporary_track_id
                            ),
                            timestamp_s=timestamp_s,
                            hand_container_overlap_ratio=hand_region_overlap_ratio(
                                proxy.mask, region_mask
                            ),
                            fingertips_inside=fingertips_inside_polygon(
                                proxy.landmarks_px, region.polygon
                            ),
                            hand_visible=True,
                            hand_continuity=continuity,
                            container_region_status=region.status,
                        )
                        frame_events.extend(engine.observe(measurement))
                        measurements.append(measurement)
                        states.append(
                            (
                                region.temporary_track_id,
                                engine.state_for(
                                    tracked.track_id,
                                    region.temporary_track_id,
                                ),
                            )
                        )
                    visible_track_ids.add(tracked.track_id)
                    rendered_hands.append(
                        RenderedHand(
                            observation=observation,
                            measurements=tuple(measurements),
                            proxy=proxy,
                            states=tuple(states),
                            handedness=detected.handedness,
                        )
                    )

                handled_missing = set(tracker_update.ambiguous_track_ids)
                handled_missing.update(tracker_update.lost_track_ids)
                for track_id in engine.pending_hand_track_ids:
                    if track_id not in visible_track_ids and track_id not in handled_missing:
                        frame_events.extend(
                            engine.mark_hand_unclear(
                                track_id,
                                timestamp_s,
                                reason="hand visibility was lost during possible overlap",
                            )
                        )

                annotated_base = draw_learned_objects(
                    typed_frame,
                    object_detections,
                    object_tracks,
                )
                annotated_base = _draw_food_container_regions(
                    annotated_base,
                    region_update.regions,
                )
                annotated = _draw_event_banner(
                    _draw_hands(annotated_base, rendered_hands),
                    frame_events,
                )
                writer.write(annotated)
                clip_writer.add_frame(frames_processed, annotated)
                counts = _write_events(events_output, frame_events)
                review_events += counts[0]
                unclear_events += counts[1]
                for event in frame_events:
                    clip_writer.trigger(event, frames_processed)
                frames_processed += 1

            if frames_processed > 0:
                final_frame_index = frames_processed - 1
                final_timestamp_s = final_frame_index / fps
                end_events: list[ContactEventRecord] = []
                for pair in engine.pending_pairs:
                    end_events.extend(
                        engine.mark_pair_unclear(
                            pair,
                            final_timestamp_s,
                            reason="video ended during possible overlap",
                        )
                    )
                counts = _write_events(events_output, end_events)
                review_events += counts[0]
                unclear_events += counts[1]
                for event in end_events:
                    clip_writer.trigger(event, final_frame_index)
    finally:
        capture.release()
        writer.release()
        clip_writer.close()
        if owns_landmarker:
            active_landmarker.close()

    result = ContactPipelineRunResult(
        input_path=input_path,
        config_path=config_path,
        model_path=model_path,
        paths=paths,
        frames_processed=frames_processed,
        video_fps=fps,
        video_width=width,
        video_height=height,
        runtime_s=round(time.perf_counter() - started_at, 6),
        review_events=review_events,
        unclear_events=unclear_events,
        clip_results=clip_writer.completed_clips,
        config=config,
        model_metadata=model_metadata,
        detector_model_metadata=_detector_model_metadata(object_detector),
    )
    paths.run_summary.write_text(
        json.dumps(result.to_summary_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return result
