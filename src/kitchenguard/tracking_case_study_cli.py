"""Evaluate staged tracking annotations with TrackEval metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kitchenguard.tracking_evaluation import evaluate_tracking_case_study


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate staged KitchenGuard tracks against fixed annotations."
    )
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = evaluate_tracking_case_study(
        args.ground_truth,
        args.predictions,
        args.output,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
