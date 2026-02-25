"""Command-line entry point for the complete recorded-video MVP."""

from __future__ import annotations

import argparse
from pathlib import Path

import structlog

from kitchenguard.detector import HSVDetectorConfig, HSVTriplet
from kitchenguard.pipeline import PipelineConfig, run_pipeline


def parse_hsv_triplet(value: str) -> HSVTriplet:
    try:
        channels = tuple(int(channel.strip()) for channel in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("HSV values must be comma-separated integers") from error
    if len(channels) != 3:
        raise argparse.ArgumentTypeError("HSV value must contain exactly three channels")
    return channels[0], channels[1], channels[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Process a recorded video into annotations, neutral events, "
            "evidence clips, and a run summary."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--zones", type=Path, required=True, help="Zone JSON configuration")
    parser.add_argument("--output", type=Path, required=True, help="Run output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace known run outputs")

    parser.add_argument("--hsv-lower", type=parse_hsv_triplet, default=(45, 120, 120))
    parser.add_argument("--hsv-upper", type=parse_hsv_triplet, default=(85, 255, 255))
    parser.add_argument("--min-area-px", type=float, default=300.0)
    parser.add_argument("--max-track-distance-px", type=float, default=50.0)
    parser.add_argument("--max-missing-frames", type=int, default=5)
    parser.add_argument("--ambiguity-margin-px", type=float, default=5.0)
    parser.add_argument("--max-transition-s", type=float, default=8.0)
    parser.add_argument("--pre-event-s", type=float, default=8.0)
    parser.add_argument("--post-event-s", type=float, default=2.0)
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
    config = PipelineConfig(
        detector=HSVDetectorConfig(
            lower_hsv=args.hsv_lower,
            upper_hsv=args.hsv_upper,
            min_area_px=args.min_area_px,
        ),
        max_track_distance_px=args.max_track_distance_px,
        max_missing_frames=args.max_missing_frames,
        ambiguity_margin_px=args.ambiguity_margin_px,
        max_transition_s=args.max_transition_s,
        pre_event_s=args.pre_event_s,
        post_event_s=args.post_event_s,
    )
    result = run_pipeline(
        args.input,
        args.zones,
        args.output,
        config=config,
        overwrite=args.overwrite,
    )

    logger = structlog.get_logger()
    logger.info(
        "run_complete",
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
