import json
from pathlib import Path

from kitchenguard.tracking_evaluation import evaluate_tracking_case_study


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_perfect_tracking_case_study_scores_one(tmp_path: Path) -> None:
    ground_truth = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    output = tmp_path / "metrics.json"
    write_rows(
        ground_truth,
        [
            {
                "frame_index": frame,
                "tracks": [{"track_id": 7, "class_id": 0, "box": [10, 10, 30, 30]}],
            }
            for frame in range(3)
        ],
    )
    write_rows(
        predictions,
        [
            {
                "frame_index": frame,
                "tracks": [
                    {
                        "temporary_track_id": 12,
                        "class_id": 0,
                        "box": [10, 10, 30, 30],
                    }
                ],
            }
            for frame in range(3)
        ],
    )

    report = evaluate_tracking_case_study(ground_truth, predictions, output)
    overall = report["overall"]

    assert isinstance(overall, dict)
    assert overall["hota"] == 1.0
    assert overall["idf1"] == 1.0
    assert overall["id_switches"] == 0
    assert overall["fragmentations"] == 0
    assert overall["track_recall"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_tracking_case_study_counts_identity_switch(tmp_path: Path) -> None:
    ground_truth = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_rows(
        ground_truth,
        [
            {
                "frame_index": frame,
                "tracks": [{"track_id": 1, "class_id": 1, "box": [10, 10, 30, 30]}],
            }
            for frame in range(2)
        ],
    )
    write_rows(
        predictions,
        [
            {
                "frame_index": frame,
                "tracks": [
                    {
                        "temporary_track_id": frame + 20,
                        "class_id": 1,
                        "box": [10, 10, 30, 30],
                    }
                ],
            }
            for frame in range(2)
        ],
    )

    report = evaluate_tracking_case_study(
        ground_truth,
        predictions,
        tmp_path / "metrics.json",
    )
    overall = report["overall"]

    assert isinstance(overall, dict)
    assert overall["id_switches"] == 1
    assert overall["idf1"] < 1.0
