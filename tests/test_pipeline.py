import json
from pathlib import Path

import pytest

from kitchenguard.pipeline import run_pipeline
from kitchenguard.synthetic_fixture import FRAME_COUNT, generate_fixture, inspect_video


def test_full_pipeline_writes_required_run_bundle(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_dir = tmp_path / "run"
    generate_fixture(input_path)

    result = run_pipeline(
        input_path,
        Path("configs/demo_zones.json"),
        output_dir,
    )

    assert result.frames_processed == FRAME_COUNT
    assert result.review_events == 1
    assert result.unclear_events == 0
    assert len(result.clip_results) == 1
    assert result.paths.annotated_video.exists()
    assert result.paths.events_jsonl.exists()
    assert result.paths.run_summary.exists()
    assert (result.paths.clips_dir / "event_0001.mp4").exists()
    assert (result.paths.clips_dir / "event_0001.json").exists()
    assert inspect_video(result.paths.annotated_video).frame_count == FRAME_COUNT
    assert inspect_video(result.paths.clips_dir / "event_0001.mp4").frame_count == 101

    events = [
        json.loads(line)
        for line in result.paths.events_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 1
    assert events[0]["event_type"] == "zone_sequence_review"
    assert events[0]["status"] == "review"

    summary = json.loads(result.paths.run_summary.read_text(encoding="utf-8"))
    assert summary["frames_processed"] == FRAME_COUNT
    assert summary["review_events"] == 1
    assert summary["unclear_events"] == 0
    assert summary["clips_written"] == 1
    assert "proof of contamination" in summary["claim_boundary"]


def test_pipeline_refuses_to_mix_with_existing_run_without_overwrite(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_dir = tmp_path / "run"
    generate_fixture(input_path)
    run_pipeline(input_path, Path("configs/demo_zones.json"), output_dir)

    with pytest.raises(FileExistsError, match="--overwrite"):
        run_pipeline(input_path, Path("configs/demo_zones.json"), output_dir)


def test_pipeline_overwrite_replaces_known_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_dir = tmp_path / "run"
    generate_fixture(input_path)
    run_pipeline(input_path, Path("configs/demo_zones.json"), output_dir)

    result = run_pipeline(
        input_path,
        Path("configs/demo_zones.json"),
        output_dir,
        overwrite=True,
    )

    assert result.review_events == 1
    assert len(tuple(result.paths.clips_dir.glob("event_*.mp4"))) == 1
    assert len(tuple(result.paths.clips_dir.glob("event_*.json"))) == 1
