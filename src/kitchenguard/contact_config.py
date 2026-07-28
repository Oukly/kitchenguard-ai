"""Validated configuration for detector-driven hand-container contact review."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast


@dataclass(frozen=True, slots=True)
class HandLandmarkerConfig:
    num_hands: int = 1
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        if self.num_hands != 1:
            raise ValueError("Contact Version 1 requires num_hands to be exactly 1")
        for name, value in (
            ("min_hand_detection_confidence", self.min_hand_detection_confidence),
            ("min_hand_presence_confidence", self.min_hand_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class ContactTrackerConfig:
    max_distance_px: float = 50.0
    max_missing_frames: int = 5
    ambiguity_margin_px: float = 5.0

    def __post_init__(self) -> None:
        if self.max_distance_px <= 0:
            raise ValueError("tracker.max_distance_px must be positive")
        if self.max_missing_frames < 0:
            raise ValueError("tracker.max_missing_frames must be non-negative")
        if self.ambiguity_margin_px < 0:
            raise ValueError("tracker.ambiguity_margin_px must be non-negative")


@dataclass(frozen=True, slots=True)
class FoodContainerRegionConfig:
    duplicate_iou_threshold: float = 0.9
    minimum_presence_duration_s: float = 0.25
    max_missing_duration_s: float = 0.75

    def __post_init__(self) -> None:
        if not 0.0 <= self.duplicate_iou_threshold <= 1.0:
            raise ValueError(
                "food_container_region.duplicate_iou_threshold must be within [0, 1]"
            )
        if self.minimum_presence_duration_s < 0:
            raise ValueError(
                "food_container_region.minimum_presence_duration_s must be non-negative"
            )
        if self.max_missing_duration_s < 0:
            raise ValueError(
                "food_container_region.max_missing_duration_s must be non-negative"
            )


@dataclass(frozen=True, slots=True)
class ContactConfig:
    frame_width: int
    frame_height: int
    hand_landmarker: HandLandmarkerConfig
    hand_proxy_padding_px: int
    tracker: ContactTrackerConfig
    food_container_region: FoodContainerRegionConfig
    minimum_overlap_ratio: float
    minimum_contact_duration_s: float
    pre_event_s: float
    post_event_s: float

    def __post_init__(self) -> None:
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("Configured frame dimensions must be positive")
        if self.hand_proxy_padding_px < 0:
            raise ValueError("hand_proxy_padding_px must be non-negative")
        if not 0.0 <= self.minimum_overlap_ratio <= 1.0:
            raise ValueError("minimum_overlap_ratio must be between 0 and 1")
        if self.minimum_contact_duration_s <= 0:
            raise ValueError("minimum_contact_duration_s must be positive")
        if self.pre_event_s < 0 or self.post_event_s < 0:
            raise ValueError("pre_event_s and post_event_s must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "hand_landmarker": {
                "num_hands": self.hand_landmarker.num_hands,
                "min_hand_detection_confidence": (
                    self.hand_landmarker.min_hand_detection_confidence
                ),
                "min_hand_presence_confidence": (
                    self.hand_landmarker.min_hand_presence_confidence
                ),
                "min_tracking_confidence": self.hand_landmarker.min_tracking_confidence,
            },
            "hand_proxy_padding_px": self.hand_proxy_padding_px,
            "tracker": {
                "max_distance_px": self.tracker.max_distance_px,
                "max_missing_frames": self.tracker.max_missing_frames,
                "ambiguity_margin_px": self.tracker.ambiguity_margin_px,
            },
            "food_container_region": {
                "duplicate_iou_threshold": (
                    self.food_container_region.duplicate_iou_threshold
                ),
                "minimum_presence_duration_s": (
                    self.food_container_region.minimum_presence_duration_s
                ),
                "max_missing_duration_s": (
                    self.food_container_region.max_missing_duration_s
                ),
            },
            "minimum_overlap_ratio": self.minimum_overlap_ratio,
            "minimum_contact_duration_s": self.minimum_contact_duration_s,
            "pre_event_s": self.pre_event_s,
            "post_event_s": self.post_event_s,
        }


def _mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return cast("dict[str, object]", value)


def _integer(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer")
    return value


def _number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{context} must be a number")
    return float(value)


def load_contact_config(path: Path) -> ContactConfig:
    """Load the strict detector-driven contact configuration."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Contact configuration not found: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in contact configuration {path}: {error}") from error

    root = _mapping(raw, "root")
    raw_landmarker = _mapping(root.get("hand_landmarker"), "hand_landmarker")
    raw_tracker = _mapping(root.get("tracker"), "tracker")
    raw_region = _mapping(
        root.get("food_container_region"), "food_container_region"
    )
    return ContactConfig(
        frame_width=_integer(root.get("frame_width"), "frame_width"),
        frame_height=_integer(root.get("frame_height"), "frame_height"),
        hand_landmarker=HandLandmarkerConfig(
            num_hands=_integer(raw_landmarker.get("num_hands"), "hand_landmarker.num_hands"),
            min_hand_detection_confidence=_number(
                raw_landmarker.get("min_hand_detection_confidence"),
                "hand_landmarker.min_hand_detection_confidence",
            ),
            min_hand_presence_confidence=_number(
                raw_landmarker.get("min_hand_presence_confidence"),
                "hand_landmarker.min_hand_presence_confidence",
            ),
            min_tracking_confidence=_number(
                raw_landmarker.get("min_tracking_confidence"),
                "hand_landmarker.min_tracking_confidence",
            ),
        ),
        hand_proxy_padding_px=_integer(
            root.get("hand_proxy_padding_px"), "hand_proxy_padding_px"
        ),
        tracker=ContactTrackerConfig(
            max_distance_px=_number(
                raw_tracker.get("max_distance_px"), "tracker.max_distance_px"
            ),
            max_missing_frames=_integer(
                raw_tracker.get("max_missing_frames"), "tracker.max_missing_frames"
            ),
            ambiguity_margin_px=_number(
                raw_tracker.get("ambiguity_margin_px"), "tracker.ambiguity_margin_px"
            ),
        ),
        food_container_region=FoodContainerRegionConfig(
            duplicate_iou_threshold=_number(
                raw_region.get("duplicate_iou_threshold"),
                "food_container_region.duplicate_iou_threshold",
            ),
            minimum_presence_duration_s=_number(
                raw_region.get("minimum_presence_duration_s"),
                "food_container_region.minimum_presence_duration_s",
            ),
            max_missing_duration_s=_number(
                raw_region.get("max_missing_duration_s"),
                "food_container_region.max_missing_duration_s",
            ),
        ),
        minimum_overlap_ratio=_number(
            root.get("minimum_overlap_ratio"), "minimum_overlap_ratio"
        ),
        minimum_contact_duration_s=_number(
            root.get("minimum_contact_duration_s"), "minimum_contact_duration_s"
        ),
        pre_event_s=_number(root.get("pre_event_s"), "pre_event_s"),
        post_event_s=_number(root.get("post_event_s"), "post_event_s"),
    )
