"""Deterministic temporal reasoning for possible hand-food-region overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from kitchenguard.types import Point

type ContactStatus = Literal["review", "unclear"]
type ContinuityStatus = Literal["reliable", "ambiguous"]
type ContactStateName = Literal[
    "IDLE", "CANDIDATE", "REVIEW_EMITTED", "UNCLEAR_EMITTED"
]


@dataclass(frozen=True, slots=True)
class HandObservation:
    temporary_track_id: int
    timestamp_s: float
    landmarks_px: tuple[Point, ...]
    proxy_polygon: tuple[Point, ...]
    continuity: ContinuityStatus

    def __post_init__(self) -> None:
        if self.temporary_track_id <= 0:
            raise ValueError("temporary_track_id must be positive")
        if self.timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        if len(self.landmarks_px) != 21:
            raise ValueError("HandObservation requires exactly 21 landmarks")
        if len(self.proxy_polygon) < 3:
            raise ValueError("HandObservation requires a proxy polygon")


@dataclass(frozen=True, slots=True)
class ContactMeasurement:
    temporary_track_id: int
    timestamp_s: float
    hand_food_overlap_ratio: float
    fingertips_inside: tuple[int, ...]
    hand_visible: bool
    continuity: ContinuityStatus

    def __post_init__(self) -> None:
        if self.temporary_track_id <= 0:
            raise ValueError("temporary_track_id must be positive")
        if self.timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        if not 0.0 <= self.hand_food_overlap_ratio <= 1.0:
            raise ValueError("hand_food_overlap_ratio must be between 0 and 1")
        if any(index not in (4, 8, 12, 16, 20) for index in self.fingertips_inside):
            raise ValueError("fingertips_inside contains a non-fingertip landmark")


@dataclass(frozen=True, slots=True)
class ContactEventRecord:
    temporary_hand_track_id: int
    food_region: str
    start_time_s: float
    end_time_s: float
    status: ContactStatus
    reason: str
    event_type: str = "possible_direct_hand_food_contact"
    utensil_status: str = "not_evaluated"

    def __post_init__(self) -> None:
        if self.temporary_hand_track_id <= 0:
            raise ValueError("temporary_hand_track_id must be positive")
        if not self.food_region.strip() or not self.reason.strip():
            raise ValueError("food_region and reason must not be empty")
        if self.start_time_s < 0 or self.end_time_s < self.start_time_s:
            raise ValueError("Event timestamps are invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "temporary_hand_track_id": self.temporary_hand_track_id,
            "food_region": self.food_region,
            "start_time_s": self.start_time_s,
            "end_time_s": self.end_time_s,
            "status": self.status,
            "utensil_status": self.utensil_status,
            "reason": self.reason,
        }


@dataclass(slots=True)
class _ContactTrackState:
    name: ContactStateName = "IDLE"
    candidate_start_time_s: float | None = None
    last_timestamp_s: float = -1.0


class ContactEventEngine:
    def __init__(
        self,
        *,
        food_region: str,
        minimum_overlap_ratio: float = 0.05,
        minimum_contact_duration_s: float = 0.5,
    ) -> None:
        if not food_region.strip():
            raise ValueError("food_region must not be empty")
        if not 0.0 <= minimum_overlap_ratio <= 1.0:
            raise ValueError("minimum_overlap_ratio must be between 0 and 1")
        if minimum_contact_duration_s <= 0:
            raise ValueError("minimum_contact_duration_s must be positive")
        self.food_region = food_region
        self.minimum_overlap_ratio = minimum_overlap_ratio
        self.minimum_contact_duration_s = minimum_contact_duration_s
        self._states: dict[int, _ContactTrackState] = {}

    @property
    def pending_track_ids(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                track_id
                for track_id, state in self._states.items()
                if state.name == "CANDIDATE"
            )
        )

    def state_for(self, track_id: int) -> ContactStateName:
        state = self._states.get(track_id)
        return "IDLE" if state is None else state.name

    def observe(
        self,
        measurement: ContactMeasurement,
    ) -> tuple[ContactEventRecord, ...]:
        state = self._states.setdefault(
            measurement.temporary_track_id, _ContactTrackState()
        )
        if measurement.timestamp_s < state.last_timestamp_s:
            raise ValueError("Track timestamps must be non-decreasing")
        state.last_timestamp_s = measurement.timestamp_s
        if state.name in ("REVIEW_EMITTED", "UNCLEAR_EMITTED"):
            return ()
        if measurement.continuity == "ambiguous":
            return self.mark_track_unclear(
                measurement.temporary_track_id,
                measurement.timestamp_s,
                reason="temporary hand-track association became ambiguous during overlap",
            )
        if not measurement.hand_visible:
            return self.mark_track_unclear(
                measurement.temporary_track_id,
                measurement.timestamp_s,
                reason="hand visibility was lost during possible overlap",
            )

        candidate = (
            measurement.hand_food_overlap_ratio >= self.minimum_overlap_ratio
            or bool(measurement.fingertips_inside)
        )
        if state.name == "IDLE":
            if candidate:
                state.name = "CANDIDATE"
                state.candidate_start_time_s = measurement.timestamp_s
            return ()

        if not candidate:
            state.name = "IDLE"
            state.candidate_start_time_s = None
            return ()

        start_time_s = state.candidate_start_time_s
        if start_time_s is None:
            raise RuntimeError("CANDIDATE state is missing its start timestamp")
        if measurement.timestamp_s - start_time_s < self.minimum_contact_duration_s:
            return ()
        state.name = "REVIEW_EMITTED"
        return (
            ContactEventRecord(
                temporary_hand_track_id=measurement.temporary_track_id,
                food_region=self.food_region,
                start_time_s=round(start_time_s, 3),
                end_time_s=round(measurement.timestamp_s, 3),
                status="review",
                reason="hand proxy persistently overlapped configured food region",
            ),
        )

    def mark_track_unclear(
        self,
        track_id: int,
        timestamp_s: float,
        *,
        reason: str,
    ) -> tuple[ContactEventRecord, ...]:
        if timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        state = self._states.get(track_id)
        if state is None or state.name != "CANDIDATE":
            return ()
        if timestamp_s < state.last_timestamp_s:
            raise ValueError("Track timestamps must be non-decreasing")
        start_time_s = state.candidate_start_time_s
        if start_time_s is None:
            raise RuntimeError("CANDIDATE state is missing its start timestamp")
        state.last_timestamp_s = timestamp_s
        state.name = "UNCLEAR_EMITTED"
        return (
            ContactEventRecord(
                temporary_hand_track_id=track_id,
                food_region=self.food_region,
                start_time_s=round(start_time_s, 3),
                end_time_s=round(timestamp_s, 3),
                status="unclear",
                reason=reason,
            ),
        )

    def mark_track_lost(
        self,
        track_id: int,
        timestamp_s: float,
    ) -> tuple[ContactEventRecord, ...]:
        return self.mark_track_unclear(
            track_id,
            timestamp_s,
            reason="temporary hand-track continuity was lost during possible overlap",
        )
