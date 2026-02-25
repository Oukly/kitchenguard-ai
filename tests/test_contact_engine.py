from kitchenguard.contact_engine import ContactEventEngine, ContactMeasurement


def measurement(
    timestamp_s: float,
    *,
    track_id: int = 1,
    overlap: float = 0.0,
    fingertips: tuple[int, ...] = (),
    visible: bool = True,
    continuity: str = "reliable",
) -> ContactMeasurement:
    assert continuity in ("reliable", "ambiguous")
    return ContactMeasurement(
        temporary_track_id=track_id,
        timestamp_s=timestamp_s,
        hand_food_overlap_ratio=overlap,
        fingertips_inside=fingertips,
        hand_visible=visible,
        continuity=continuity,
    )


def test_persistent_overlap_at_threshold_emits_one_review() -> None:
    engine = ContactEventEngine(
        food_region="food",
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
    assert emitted[0].status == "review"
    assert emitted[0].start_time_s == 1.0
    assert emitted[0].end_time_s == 1.5
    assert engine.state_for(1) == "REVIEW_EMITTED"


def test_fingertip_inside_starts_candidate_without_overlap() -> None:
    engine = ContactEventEngine(food_region="food", minimum_contact_duration_s=0.5)

    engine.observe(measurement(0.0, fingertips=(8,)))
    events = engine.observe(measurement(0.5, fingertips=(8,)))

    assert len(events) == 1
    assert events[0].status == "review"


def test_brief_overlap_resets_and_later_attempt_can_succeed() -> None:
    engine = ContactEventEngine(food_region="food", minimum_contact_duration_s=0.5)
    engine.observe(measurement(0.0, overlap=0.2))
    assert engine.observe(measurement(0.2, overlap=0.0)) == ()
    assert engine.state_for(1) == "IDLE"

    engine.observe(measurement(1.0, overlap=0.2))
    events = engine.observe(measurement(1.5, overlap=0.2))

    assert len(events) == 1
    assert events[0].start_time_s == 1.0


def test_no_overlap_produces_no_event() -> None:
    engine = ContactEventEngine(food_region="food")

    assert engine.observe(measurement(0.0)) == ()
    assert engine.observe(measurement(1.0)) == ()


def test_lost_visibility_during_candidate_emits_unclear() -> None:
    engine = ContactEventEngine(food_region="food")
    engine.observe(measurement(1.0, overlap=0.2))

    events = engine.observe(measurement(1.2, visible=False))

    assert len(events) == 1
    assert events[0].status == "unclear"
    assert "visibility" in events[0].reason


def test_ambiguous_continuity_during_candidate_emits_unclear() -> None:
    engine = ContactEventEngine(food_region="food")
    engine.observe(measurement(1.0, overlap=0.2))

    events = engine.observe(measurement(1.1, overlap=0.2, continuity="ambiguous"))

    assert len(events) == 1
    assert events[0].status == "unclear"
    assert "ambiguous" in events[0].reason


def test_track_loss_and_video_end_uncertainty_are_supported() -> None:
    lost = ContactEventEngine(food_region="food")
    lost.observe(measurement(1.0, overlap=0.2))
    lost_events = lost.mark_track_lost(1, 1.2)
    assert len(lost_events) == 1
    assert "continuity" in lost_events[0].reason

    ended = ContactEventEngine(food_region="food")
    ended.observe(measurement(2.0, overlap=0.2))
    end_events = ended.mark_track_unclear(
        1, 2.2, reason="video ended during possible overlap"
    )
    assert len(end_events) == 1
    assert "video ended" in end_events[0].reason


def test_timestamps_must_not_move_backwards() -> None:
    engine = ContactEventEngine(food_region="food")
    engine.observe(measurement(1.0))

    try:
        engine.observe(measurement(0.9))
    except ValueError as error:
        assert "non-decreasing" in str(error)
    else:
        raise AssertionError("Expected decreasing timestamp to fail")
