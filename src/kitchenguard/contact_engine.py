"""Temporal reasoning for possible hand-to-detected-container overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from kitchenguard.types import Point

type ContactStatus = Literal["review", "unclear"]
type ContinuityStatus = Literal["reliable", "ambiguous"]
type ContainerRegionStatus = Literal["live", "temporarily_missing", "ambiguous"]
type ContactStateName = Literal[
    "IDLE", "CANDIDATE", "REVIEW_EMITTED", "UNCLEAR_EMITTED"
]
type ContactPair = tuple[int, int]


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
    temporary_hand_track_id: int
    temporary_food_container_track_id: int
    timestamp_s: float
    hand_container_overlap_ratio: float
    fingertips_inside: tuple[int, ...]
    hand_visible: bool
    hand_continuity: ContinuityStatus
    container_region_status: ContainerRegionStatus

    def __post_init__(self) -> None:
        if self.temporary_hand_track_id <= 0:
            raise ValueError("temporary_hand_track_id must be positive")
        if self.temporary_food_container_track_id <= 0:
            raise ValueError("temporary_food_container_track_id must be positive")
        if self.timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        if not 0.0 <= self.hand_container_overlap_ratio <= 1.0:
            raise ValueError("hand_container_overlap_ratio must be between 0 and 1")
        if any(index not in (4, 8, 12, 16, 20) for index in self.fingertips_inside):
            raise ValueError("fingertips_inside contains a non-fingertip landmark")


@dataclass(frozen=True, slots=True)
class ContactEventRecord:
    temporary_hand_track_id: int
    temporary_food_container_track_id: int
    start_time_s: float
    end_time_s: float
    confirmed_overlap_duration_s: float
    status: ContactStatus
    reason: str
    event_type: str = "possible_direct_hand_food_container_contact"
    region_source: str = "learned_food_container_box"
    utensil_status: str = "not_evaluated"

    def __post_init__(self) -> None:
        if self.temporary_hand_track_id <= 0:
            raise ValueError("temporary_hand_track_id must be positive")
        if self.temporary_food_container_track_id <= 0:
            raise ValueError("temporary_food_container_track_id must be positive")
        if not self.region_source.strip() or not self.reason.strip():
            raise ValueError("region_source and reason must not be empty")
        if self.start_time_s < 0 or self.end_time_s < self.start_time_s:
            raise ValueError("Event timestamps are invalid")
        if self.confirmed_overlap_duration_s < 0:
            raise ValueError("confirmed_overlap_duration_s must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "temporary_hand_track_id": self.temporary_hand_track_id,
            "temporary_food_container_track_id": (
                self.temporary_food_container_track_id
            ),
            "region_source": self.region_source,
            "start_time_s": self.start_time_s,
            "end_time_s": self.end_time_s,
            "confirmed_overlap_duration_s": self.confirmed_overlap_duration_s,
            "status": self.status,
            "utensil_status": self.utensil_status,
            "reason": self.reason,
        }


@dataclass(slots=True)
class _ContactPairState:
    name: ContactStateName = "IDLE"
    candidate_start_time_s: float | None = None
    confirmed_overlap_duration_s: float = 0.0
    last_confirmed_timestamp_s: float | None = None
    last_timestamp_s: float = -1.0


class ContactEventEngine:
    def __init__(
        self,
        *,
        minimum_overlap_ratio: float = 0.05,
        minimum_contact_duration_s: float = 0.5,
    ) -> None:
        if not 0.0 <= minimum_overlap_ratio <= 1.0:
            raise ValueError("minimum_overlap_ratio must be between 0 and 1")
        if minimum_contact_duration_s <= 0:
            raise ValueError("minimum_contact_duration_s must be positive")
        self.minimum_overlap_ratio = minimum_overlap_ratio
        self.minimum_contact_duration_s = minimum_contact_duration_s
        self._states: dict[ContactPair, _ContactPairState] = {}

    @property
    def pending_pairs(self) -> tuple[ContactPair, ...]:
        return tuple(
            sorted(pair for pair, state in self._states.items() if state.name == "CANDIDATE")
        )

    @property
    def pending_hand_track_ids(self) -> tuple[int, ...]:
        return tuple(sorted({hand_id for hand_id, _container_id in self.pending_pairs}))

    def state_for(
        self, hand_track_id: int, food_container_track_id: int
    ) -> ContactStateName:
        state = self._states.get((hand_track_id, food_container_track_id))
        return "IDLE" if state is None else state.name

    def observe(
        self,
        measurement: ContactMeasurement,
    ) -> tuple[ContactEventRecord, ...]:
        pair = (
            measurement.temporary_hand_track_id,
            measurement.temporary_food_container_track_id,
        )
        state = self._states.setdefault(pair, _ContactPairState())
        if measurement.timestamp_s < state.last_timestamp_s:
            raise ValueError("Pair timestamps must be non-decreasing")
        state.last_timestamp_s = measurement.timestamp_s
        if state.name in ("REVIEW_EMITTED", "UNCLEAR_EMITTED"):
            return ()
        if measurement.hand_continuity == "ambiguous":
            return self.mark_pair_unclear(
                pair,
                measurement.timestamp_s,
                reason="temporary hand-track association became ambiguous during overlap",
            )
        if not measurement.hand_visible:
            return self.mark_pair_unclear(
                pair,
                measurement.timestamp_s,
                reason="hand visibility was lost during possible overlap",
            )
        if measurement.container_region_status == "ambiguous":
            return self.mark_pair_unclear(
                pair,
                measurement.timestamp_s,
                reason=(
                    "temporary food-container region association became ambiguous "
                    "during overlap"
                ),
            )
        if measurement.container_region_status == "temporarily_missing":
            if state.name == "CANDIDATE":
                state.last_confirmed_timestamp_s = None
            return ()

        candidate = (
            measurement.hand_container_overlap_ratio >= self.minimum_overlap_ratio
            or bool(measurement.fingertips_inside)
        )
        if state.name == "IDLE":
            if candidate:
                state.name = "CANDIDATE"
                state.candidate_start_time_s = measurement.timestamp_s
                state.confirmed_overlap_duration_s = 0.0
                state.last_confirmed_timestamp_s = measurement.timestamp_s
            return ()

        if not candidate:
            state.name = "IDLE"
            state.candidate_start_time_s = None
            state.confirmed_overlap_duration_s = 0.0
            state.last_confirmed_timestamp_s = None
            return ()

        if state.last_confirmed_timestamp_s is not None:
            state.confirmed_overlap_duration_s += (
                measurement.timestamp_s - state.last_confirmed_timestamp_s
            )
        state.last_confirmed_timestamp_s = measurement.timestamp_s
        if (
            state.confirmed_overlap_duration_s + 1e-9
            < self.minimum_contact_duration_s
        ):
            return ()

        start_time_s = state.candidate_start_time_s
        if start_time_s is None:
            raise RuntimeError("CANDIDATE state is missing its start timestamp")
        state.name = "REVIEW_EMITTED"
        return (
            ContactEventRecord(
                temporary_hand_track_id=pair[0],
                temporary_food_container_track_id=pair[1],
                start_time_s=round(start_time_s, 3),
                end_time_s=round(measurement.timestamp_s, 3),
                confirmed_overlap_duration_s=round(
                    state.confirmed_overlap_duration_s, 3
                ),
                status="review",
                reason=(
                    "hand proxy persistently overlapped a detected food-container "
                    "bounding-box region"
                ),
            ),
        )

    def mark_pair_unclear(
        self,
        pair: ContactPair,
        timestamp_s: float,
        *,
        reason: str,
    ) -> tuple[ContactEventRecord, ...]:
        if timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        state = self._states.get(pair)
        if state is None or state.name != "CANDIDATE":
            return ()
        if timestamp_s < state.last_timestamp_s:
            raise ValueError("Pair timestamps must be non-decreasing")
        start_time_s = state.candidate_start_time_s
        if start_time_s is None:
            raise RuntimeError("CANDIDATE state is missing its start timestamp")
        state.last_timestamp_s = timestamp_s
        state.name = "UNCLEAR_EMITTED"
        return (
            ContactEventRecord(
                temporary_hand_track_id=pair[0],
                temporary_food_container_track_id=pair[1],
                start_time_s=round(start_time_s, 3),
                end_time_s=round(timestamp_s, 3),
                confirmed_overlap_duration_s=round(
                    state.confirmed_overlap_duration_s, 3
                ),
                status="unclear",
                reason=reason,
            ),
        )

    def mark_hand_unclear(
        self,
        hand_track_id: int,
        timestamp_s: float,
        *,
        reason: str,
    ) -> tuple[ContactEventRecord, ...]:
        events: list[ContactEventRecord] = []
        for pair in self.pending_pairs:
            if pair[0] == hand_track_id:
                events.extend(
                    self.mark_pair_unclear(pair, timestamp_s, reason=reason)
                )
        return tuple(events)

    def mark_container_unclear(
        self,
        food_container_track_id: int,
        timestamp_s: float,
        *,
        reason: str,
    ) -> tuple[ContactEventRecord, ...]:
        events: list[ContactEventRecord] = []
        for pair in self.pending_pairs:
            if pair[1] == food_container_track_id:
                events.extend(
                    self.mark_pair_unclear(pair, timestamp_s, reason=reason)
                )
        return tuple(events)
