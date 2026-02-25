import json
from pathlib import Path

import numpy as np

from kitchenguard.clip_buffer import EvidenceClipWriter, run_evidence_video
from kitchenguard.event_engine import EventRecord
from kitchenguard.synthetic_fixture import generate_fixture, inspect_video


def review_event() -> EventRecord:
    return EventRecord(
        track_id=1,
        source_zone="source",
        destination_zone="prep",
        start_time_s=1.0,
        end_time_s=2.0,
        status="review",
        reason="same temporary track entered source then prep",
    )


def frame_with_value(value: int, *, width: int = 64, height: int = 48) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_pre_event_ring_buffer_is_bounded(tmp_path: Path) -> None:
    writer = EvidenceClipWriter(
        output_dir=tmp_path,
        fps=10.0,
        frame_size=(64, 48),
        pre_event_s=1.0,
        post_event_s=1.0,
    )

    for frame_index in range(50):
        writer.add_frame(frame_index, frame_with_value(frame_index))

    assert writer.buffered_frame_count == 11
    assert writer.completed_clips == ()
    writer.close()


def test_clip_contains_requested_pre_and_post_context(tmp_path: Path) -> None:
    writer = EvidenceClipWriter(
        output_dir=tmp_path,
        fps=10.0,
        frame_size=(64, 48),
        pre_event_s=1.0,
        post_event_s=1.0,
    )

    for frame_index in range(31):
        writer.add_frame(frame_index, frame_with_value(frame_index))
        if frame_index == 20:
            writer.trigger(review_event(), frame_index)
    writer.close()

    assert len(writer.completed_clips) == 1
    result = writer.completed_clips[0]
    assert result.actual_start_frame_index == 10
    assert result.trigger_frame_index == 20
    assert result.actual_end_frame_index == 30
    assert result.frames_written == 21
    assert result.complete

    video_report = inspect_video(result.clip_path)
    assert video_report.frame_count == 21
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["actual_start_frame_index"] == 10
    assert metadata["trigger_frame_index"] == 20
    assert metadata["actual_end_frame_index"] == 30
    assert metadata["complete"] is True
    assert metadata["event"]["status"] == "review"


def test_close_marks_short_post_context_incomplete(tmp_path: Path) -> None:
    writer = EvidenceClipWriter(
        output_dir=tmp_path,
        fps=10.0,
        frame_size=(64, 48),
        pre_event_s=1.0,
        post_event_s=2.0,
    )

    for frame_index in range(11):
        writer.add_frame(frame_index, frame_with_value(frame_index))
    writer.trigger(review_event(), 10)
    writer.add_frame(11, frame_with_value(11))
    writer.close()

    result = writer.completed_clips[0]
    assert not result.complete
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["complete"] is False


def test_fixture_writes_complete_clip_with_pre_and_post_context(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_dir = tmp_path / "clips"
    generate_fixture(input_path)

    report = run_evidence_video(
        input_path,
        Path("configs/demo_zones.json"),
        output_dir,
        pre_event_s=8.0,
        post_event_s=2.0,
    )

    assert report.review_events == 1
    assert report.unclear_events == 0
    assert len(report.clip_results) == 1
    result = report.clip_results[0]
    assert result.trigger_frame_index == 89
    assert result.actual_start_frame_index == 9
    assert result.actual_end_frame_index == 109
    assert result.frames_written == 101
    assert result.complete
    assert inspect_video(result.clip_path).frame_count == 101
    assert result.metadata_path.exists()
