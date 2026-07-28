import pytest

from kitchenguard.contact_engine import ContactEventEngine, ContactMeasurement


def measurement(
    timestamp_s: float,
    *,
    hand_id: int = 1,
    container_id: int = 10,
    overlap: float = 0.0,
    fingertips: tuple[int, ...] = (),
    visible: bool = True,
    hand_continuity: str = "reliable",
    region_status: str = "live",
) -> ContactMeasurement:
    assert hand_continuity in ("reliable", "ambiguous")
    assert region_status in ("live", "temporarily_missing", "ambiguous")
    return ContactMeasurement(
        temporary_hand_track_id=hand_id,
        temporary_food_container_track_id=container_id,
        timestamp_s=timestamp_s,
        hand_container_overlap_ratio=overlap,
        fingertips_inside=fingertips,
        hand_visible=visible,
        hand_continuity=hand_continuity,
        container_region_status=region_status,
    )


def test_persistent_overlap_at_threshold_emits_one_review_per_pair() -> None:
    engine = ContactEventEngine(
        minimum_overlap_ratio=0.05,
        minimum_contact_duration_s=0.5,
    )

    emitted = [
        *engine.observe(measurement(1.0, overlap=0.05)),
        *engine.observe(measurement(1.4, overlap=0.05)),
        *engine.observe(measurement(1.5, overlap=0.05)),
        *engine.observe(measurement(1.6, overlap=0.2)),
    ]

    assert len(emitted) == 1
    assert emitted[0].event_type == "possible_direct_hand_food_container_contact"
    assert emitted[0].temporary_food_container_track_id == 10
    assert emitted[0].confirmed_overlap_duration_s == 0.5
    assert emitted[0].status == "review"
    assert engine.state_for(1, 10) == "REVIEW_EMITTED"


def test_fingertip_inside_starts_candidate_without_overlap() -> None:
    engine = ContactEventEngine(minimum_contact_duration_s=0.5)

    engine.observe(measurement(0.0, fingertips=(8,)))
    events = engine.observe(measurement(0.5, fingertips=(8,)))

    assert len(events) == 1
    assert events[0].status == "review"


def test_brief_overlap_resets_and_later_attempt_can_succeed() -> None:
    engine = ContactEventEngine(minimum_contact_duration_s=0.5)
    engine.observe(measurement(0.0, overlap=0.2))
    assert engine.observe(measurement(0.2, overlap=0.0)) == ()
    assert engine.state_for(1, 10) == "IDLE"

    engine.observe(measurement(1.0, overlap=0.2))
    events = engine.observe(measurement(1.5, overlap=0.2))

    assert len(events) == 1
    assert events[0].start_time_s == 1.0


def test_distinct_container_pairs_have_independent_state() -> None:
    engine = ContactEventEngine(minimum_contact_duration_s=0.5)
    engine.observe(measurement(0.0, container_id=10, overlap=0.2))
    engine.observe(measurement(0.2, container_id=20, overlap=0.2))

    first = engine.observe(measurement(0.5, container_id=10, overlap=0.2))
    second = engine.observe(measurement(0.7, container_id=20, overlap=0.2))

    assert [event.temporary_food_container_track_id for event in (*first, *second)] == [
        10,
        20,
    ]


def test_temporary_container_loss_suspends_confirmed_timing() -> None:
    engine = ContactEventEngine(minimum_contact_duration_s=0.5)
    engine.observe(measurement(0.0, overlap=0.2))
    engine.observe(measurement(0.2, overlap=0.2))
    assert (
        engine.observe(
            measurement(0.4, overlap=0.2, region_status="temporarily_missing")
        )
        == ()
    )
    assert engine.observe(measurement(0.7, overlap=0.2)) == ()
    events = engine.observe(measurement(1.0, overlap=0.2))

    assert len(events) == 1
    assert events[0].start_time_s == 0.0
    assert events[0].end_time_s == 1.0
    assert events[0].confirmed_overlap_duration_s == 0.5


def test_reacquired_container_without_overlap_resets_candidate() -> None:
    engine = ContactEventEngine()
    engine.observe(measurement(0.0, overlap=0.2))
    engine.observe(
        measurement(0.2, overlap=0.2, region_status="temporarily_missing")
    )
    assert engine.observe(measurement(0.4, overlap=0.0)) == ()
    assert engine.state_for(1, 10) == "IDLE"


def test_hand_and_container_uncertainty_target_only_pending_pairs() -> None:
    engine = ContactEventEngine()
    engine.observe(measurement(1.0, container_id=10, overlap=0.2))
    engine.observe(measurement(1.0, container_id=20, overlap=0.2))

    container_events = engine.mark_container_unclear(
        10, 1.2, reason="container expired"
    )
    hand_events = engine.mark_hand_unclear(1, 1.3, reason="hand disappeared")

    assert [event.temporary_food_container_track_id for event in container_events] == [10]
    assert [event.temporary_food_container_track_id for event in hand_events] == [20]


def test_ambiguity_and_visibility_emit_unclear_only_during_candidate() -> None:
    hand = ContactEventEngine()
    hand.observe(measurement(1.0, overlap=0.2))
    hand_events = hand.observe(
        measurement(1.1, overlap=0.2, hand_continuity="ambiguous")
    )

    container = ContactEventEngine()
    container.observe(measurement(1.0, overlap=0.2))
    container_events = container.observe(
        measurement(1.1, overlap=0.2, region_status="ambiguous")
    )

    hidden = ContactEventEngine()
    assert hidden.observe(measurement(1.0, visible=False)) == ()
    assert hand_events[0].status == "unclear"
    assert container_events[0].status == "unclear"


def test_timestamps_must_not_move_backwards() -> None:
    engine = ContactEventEngine()
    engine.observe(measurement(1.0))

    with pytest.raises(ValueError, match="non-decreasing"):
        engine.observe(measurement(0.9))
