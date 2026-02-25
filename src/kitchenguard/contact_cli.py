"""CLI for possible direct hand-configured-food-region contact review."""

from __future__ import annotations

import argparse
from pathlib import Path

import structlog

from kitchenguard.contact_pipeline import run_contact_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument(
        "--config", type=Path, required=True, help="Contact JSON configuration"
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="MediaPipe Hand Landmarker task"
    )
    parser.add_argument("--output", type=Path, required=True, help="Run output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace known run outputs")
    return parser


def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.KeyValueRenderer(
                key_order=[
                    "event",
                    "frames_processed",
                    "video_fps",
                    "runtime_s",
                    "review_events",
                    "unclear_events",
                ]
            ),
        ],
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def main() -> None:
    args = build_parser().parse_args()
    configure_logging()
    result = run_contact_pipeline(
        args.input,
        args.config,
        args.model,
        args.output,
        overwrite=args.overwrite,
    )
    structlog.get_logger().info(
        "contact_run_complete",
        frames_processed=result.frames_processed,
        video_fps=result.video_fps,
        runtime_s=result.runtime_s,
        review_events=result.review_events,
        unclear_events=result.unclear_events,
        annotated_video=str(result.paths.annotated_video),
        events_jsonl=str(result.paths.events_jsonl),
        clips_dir=str(result.paths.clips_dir),
        run_summary=str(result.paths.run_summary),
    )


if __name__ == "__main__":
    main()
