import json
from pathlib import Path

from kitchenguard.event_engine import (
    TrackZoneObservation,
    ZoneSequenceEventEngine,
    run_event_video,
)
from kitchenguard.synthetic_fixture import generate_fixture


def observation(
    track_id: int,
    timestamp_s: float,
    *zone_names: str,
) -> TrackZoneObservation:
    return TrackZoneObservation(
        track_id=track_id,
        timestamp_s=timestamp_s,
        zone_names=frozenset(zone_names),
    )


def test_valid_source_to_prep_sequence_produces_one_review() -> None:
    engine = ZoneSequenceEventEngine(max_transition_s=5.0)

    emitted = [
        *engine.observe(observation(3, 0.0)),
        *engine.observe(observation(3, 1.0, "source")),
        *engine.observe(observation(3, 1.5, "source")),
        *engine.observe(observation(3, 2.0)),
        *engine.observe(observation(3, 4.0, "prep")),
    ]

    assert len(emitted) == 1
    event = emitted[0]
    assert event.status == "review"
    assert event.track_id == 3
    assert event.start_time_s == 1.0
    assert event.end_time_s == 4.0
    assert event.reason == "same temporary track entered source then prep"


def test_prep_without_source_produces_no_event() -> None:
    engine = ZoneSequenceEventEngine()

    assert engine.observe(observation(1, 0.0)) == ()
    assert engine.observe(observation(1, 1.0, "prep")) == ()


def test_transition_after_timeout_produces_no_event() -> None:
    engine = ZoneSequenceEventEngine(max_transition_s=2.0)

    engine.observe(observation(1, 0.0, "source"))
    engine.observe(observation(1, 1.0))

    assert engine.observe(observation(1, 3.0, "prep")) == ()


def test_lost_track_with_pending_source_produces_unclear() -> None:
    engine = ZoneSequenceEventEngine()
    engine.observe(observation(3, 1.0, "source"))

    events = engine.mark_track_lost(3)

    assert len(events) == 1
    assert events[0].status == "unclear"
    assert events[0].track_id == 3
    assert events[0].reason == "track continuity lost before destination-zone entry"


def test_repeated_frames_inside_zones_do_not_duplicate_event() -> None:
    engine = ZoneSequenceEventEngine()
    engine.observe(observation(1, 1.0, "source"))
    engine.observe(observation(1, 2.0))

    emitted = [
        *engine.observe(observation(1, 3.0, "prep")),
        *engine.observe(observation(1, 3.1, "prep")),
        *engine.observe(observation(1, 3.2, "prep")),
        *engine.observe(observation(1, 4.0)),
        *engine.observe(observation(1, 5.0, "prep")),
    ]

    assert len(emitted) == 1
    assert emitted[0].status == "review"


def test_ambiguous_continuity_with_pending_source_produces_unclear() -> None:
    engine = ZoneSequenceEventEngine()
    engine.observe(observation(4, 1.0, "source"))

    events = engine.observe(
        TrackZoneObservation(
            track_id=4,
            timestamp_s=2.0,
            zone_names=frozenset(),
            continuity="ambiguous",
        )
    )

    assert len(events) == 1
    assert events[0].status == "unclear"
    assert "ambiguous" in events[0].reason


def test_simultaneous_first_entry_does_not_count_as_sequence() -> None:
    engine = ZoneSequenceEventEngine()

    assert engine.observe(observation(1, 1.0, "source", "prep")) == ()


def test_fixture_produces_exactly_one_review_event(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_path = tmp_path / "events.jsonl"
    generate_fixture(input_path)

    report = run_event_video(
        input_path,
        Path("configs/demo_zones.json"),
        output_path,
    )
    payloads = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert report.review_events == 1
    assert report.unclear_events == 0
    assert len(payloads) == 1
    assert payloads[0]["event_type"] == "zone_sequence_review"
    assert payloads[0]["track_id"] == 1
    assert payloads[0]["status"] == "review"
