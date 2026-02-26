"""Compare PyTorch, Python ONNX, or C++ detection JSONL artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kitchenguard.detection_parity import compare_detection_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--minimum-iou", type=float, default=0.99)
    parser.add_argument("--maximum-score-difference", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_detection_jsonl(
        args.reference,
        args.candidate,
        minimum_iou=args.minimum_iou,
        maximum_score_difference=args.maximum_score_difference,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
