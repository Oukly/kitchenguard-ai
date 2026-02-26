"""Acquire, sample, and validate KitchenGuard ML datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kitchenguard.ml_dataset import (
    assemble_yolo_dataset,
    freeze_target_candidate_manifests,
    load_selected_metadata,
    materialize_open_images_dataset,
    merge_reviewed_yolo_export,
    quarantine_flagged_hard_negatives,
    sample_video_frames,
    select_open_images,
    validate_yolo_dataset,
    write_yolo_review_pages,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    open_images = commands.add_parser("open-images")
    open_images.add_argument("--annotations", required=True)
    open_images.add_argument("--metadata", required=True)
    open_images.add_argument("--split", choices=("train", "validation", "test"), required=True)
    open_images.add_argument("--per-class-images", type=int, default=300)
    open_images.add_argument("--hard-negative-images", type=int, default=150)
    open_images.add_argument("--seed", type=int, default=2026)
    open_images.add_argument("--output", type=Path, required=True)

    sample = commands.add_parser("sample-video")
    sample.add_argument("--input", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--max-frames", type=int, default=40)
    sample.add_argument("--duplicate-hamming-distance", type=int, default=4)

    validate = commands.add_parser("validate")
    validate.add_argument("--dataset", type=Path, required=True)

    assemble = commands.add_parser("assemble")
    assemble.add_argument("--public", type=Path, required=True)
    assemble.add_argument("--additional-train", type=Path)
    assemble.add_argument("--output", type=Path, required=True)
    assemble.add_argument("--overwrite", action="store_true")

    review = commands.add_parser("review-pages")
    review.add_argument("--dataset", type=Path, required=True)
    review.add_argument("--split", choices=("train", "validation", "test"), required=True)
    review.add_argument("--output", type=Path, required=True)

    quarantine = commands.add_parser("quarantine-hard-negatives")
    quarantine.add_argument("--dataset", type=Path, required=True)
    quarantine.add_argument("--audit-report", type=Path, required=True)
    quarantine.add_argument("--output", type=Path, required=True)

    merge = commands.add_parser("merge-reviewed")
    merge.add_argument("--base", type=Path, required=True)
    merge.add_argument("--reviewed-zip", type=Path, required=True)
    merge.add_argument("--split", default="test")
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--overwrite", action="store_true")

    freeze = commands.add_parser("freeze-candidates")
    freeze.add_argument("--candidates", type=Path, required=True)
    freeze.add_argument("--splits", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "open-images":
        groups = select_open_images(
            args.annotations,
            per_class_images=args.per_class_images,
            hard_negative_images=args.hard_negative_images,
            seed=args.seed,
        )
        metadata = load_selected_metadata(
            args.metadata,
            {group.image_id for group in groups},
        )
        manifest = materialize_open_images_dataset(
            groups,
            metadata,
            split=args.split,
            output_dir=args.output,
            annotations_source=args.annotations,
            metadata_source=args.metadata,
        )
        print(f"open_images_ready images={len(groups)} manifest={manifest}")
    elif args.command == "sample-video":
        manifest = sample_video_frames(
            args.input,
            args.output,
            max_frames=args.max_frames,
            duplicate_hamming_distance=args.duplicate_hamming_distance,
        )
        print(f"sampled_video_ready manifest={manifest}")
    elif args.command == "validate":
        report = validate_yolo_dataset(args.dataset)
        print(json.dumps(report, indent=2))
    elif args.command == "assemble":
        manifest = assemble_yolo_dataset(
            args.public,
            args.output,
            additional_train_root=args.additional_train,
            overwrite=args.overwrite,
        )
        print(f"dataset_assembly_ready manifest={manifest}")
    elif args.command == "review-pages":
        report = write_yolo_review_pages(
            args.dataset,
            args.split,
            args.output,
        )
        print(f"dataset_review_ready report={report}")
    elif args.command == "quarantine-hard-negatives":
        report = quarantine_flagged_hard_negatives(
            args.dataset,
            args.audit_report,
            args.output,
        )
        print(f"hard_negative_quarantine_ready report={report}")
    elif args.command == "merge-reviewed":
        report = merge_reviewed_yolo_export(
            args.base,
            args.reviewed_zip,
            args.output,
            split=args.split,
            overwrite=args.overwrite,
        )
        print(f"reviewed_annotations_merged report={report}")
    else:
        output = freeze_target_candidate_manifests(
            args.candidates,
            args.splits,
            args.output,
        )
        print(f"candidate_registry_ready output={output}")


if __name__ == "__main__":
    main()
