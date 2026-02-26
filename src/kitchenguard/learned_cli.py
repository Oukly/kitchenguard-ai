"""Run learned object detection and temporary tracking on recorded video."""

from __future__ import annotations

import argparse
from pathlib import Path

from kitchenguard.learned_detector import create_learned_detector
from kitchenguard.learned_pipeline import run_learned_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tracker", choices=("bytetrack", "centroid"), default="bytetrack")
    parser.add_argument("--device", default="cpu", help="PyTorch device for .pt models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    detector = create_learned_detector(
        args.model,
        args.manifest,
        device=args.device,
    )
    result = run_learned_pipeline(
        args.input,
        args.output,
        detector,
        tracker_name=args.tracker,
        overwrite=args.overwrite,
    )
    print(
        "learned_run_complete"
        f" frames={result.frames_processed}"
        f" detections={result.total_detections}"
        f" tracks={len(result.unique_track_ids)}"
        f" output={result.paths.output_dir}"
    )


if __name__ == "__main__":
    main()
