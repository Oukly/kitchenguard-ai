"""Train, evaluate, and export KitchenGuard YOLO26 detector experiments."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import yaml

from kitchenguard.detection_evaluation import (
    evaluate_detector,
    select_confidence_threshold,
)
from kitchenguard.learned_detector import (
    CocoBaselineDetector,
    create_learned_detector,
)
from kitchenguard.model_manifest import (
    ModelManifest,
    load_model_manifest,
    sha256_file,
    write_model_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--model", default="yolo26n.pt")
    train.add_argument("--name", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", default="mps")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=20)
    train.add_argument("--seed", type=int, default=2026)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--split", required=True)
    evaluate.add_argument("--model", type=Path)
    evaluate.add_argument("--manifest", type=Path)
    evaluate.add_argument("--coco-baseline", action="store_true")
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--output", type=Path, required=True)

    threshold = commands.add_parser("select-threshold")
    threshold.add_argument("--dataset", type=Path, required=True)
    threshold.add_argument("--split", required=True)
    threshold.add_argument("--model", type=Path, required=True)
    threshold.add_argument("--manifest", type=Path, required=True)
    threshold.add_argument("--device", default="cpu")
    threshold.add_argument("--output", type=Path, required=True)
    threshold.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write the selected threshold back to --manifest.",
    )

    export = commands.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--data", type=Path, required=True)
    export.add_argument("--dataset-manifest", type=Path, required=True)
    export.add_argument("--model-output", type=Path, required=True)
    export.add_argument("--manifest-output", type=Path, required=True)
    export.add_argument("--model-name")
    export.add_argument("--confidence-threshold", type=float, required=True)
    return parser


def _dataset_classes(data_path: Path) -> tuple[str, ...]:
    raw = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names: Any = raw["names"]
    if isinstance(names, dict):
        return tuple(str(names[index]) for index in sorted(names))
    return tuple(str(name) for name in names)


def _train(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model = YOLO(args.model)
    result: Any = model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=640,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        project=str(args.output.resolve()),
        name=args.name,
        exist_ok=False,
        end2end=True,
    )
    save_dir = Path(result.save_dir)
    summary = {
        "experiment": args.name,
        "model_start": args.model,
        "data": str(args.data),
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "device": args.device,
        "end2end": True,
        "input_size": 640,
        "save_dir": str(save_dir),
        "best_checkpoint": str(save_dir / "weights" / "best.pt"),
        "last_checkpoint": str(save_dir / "weights" / "last.pt"),
    }
    (save_dir / "experiment.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def _evaluate(args: argparse.Namespace) -> None:
    if args.coco_baseline:
        if args.model is not None or args.manifest is not None:
            raise ValueError("--coco-baseline cannot be combined with model arguments")
        detector = CocoBaselineDetector(device=args.device)
    else:
        if args.model is None or args.manifest is None:
            raise ValueError("--model and --manifest are required for trained evaluation")
        detector = create_learned_detector(
            args.model,
            args.manifest,
            device=args.device,
        )
    report = evaluate_detector(
        detector,
        args.dataset,
        args.split,
        args.output,
    )
    print(json.dumps(report, indent=2))


def _export(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model = YOLO(str(args.checkpoint))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=640,
            batch=1,
            opset=17,
            dynamic=False,
            simplify=True,
            end2end=True,
        )
    )
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, args.model_output)
    manifest = ModelManifest(
        model_name=args.model_name or args.checkpoint.stem,
        framework="ultralytics-yolo26-onnx",
        classes=_dataset_classes(args.data),
        input_width=640,
        input_height=640,
        padding_color=(114, 114, 114),
        confidence_threshold=args.confidence_threshold,
        end2end=True,
        output_shape=(1, 300, 6),
        dataset_sha256=sha256_file(args.dataset_manifest),
        weights_sha256=sha256_file(args.model_output),
        pytorch_sha256=sha256_file(args.checkpoint),
        license="AGPL-3.0-only",
    )
    write_model_manifest(args.manifest_output, manifest)
    print(
        f"onnx_export_ready model={args.model_output} "
        f"manifest={args.manifest_output}"
    )


def _select_threshold(args: argparse.Namespace) -> None:
    detector = create_learned_detector(
        args.model,
        args.manifest,
        device=args.device,
    )
    report = select_confidence_threshold(
        detector,
        args.dataset,
        args.split,
        args.output,
    )
    if args.update_manifest:
        manifest = load_model_manifest(args.manifest)
        write_model_manifest(
            args.manifest,
            replace(
                manifest,
                confidence_threshold=cast(float, report["selected_threshold"]),
            ),
        )
        report["updated_manifest"] = str(args.manifest)
        args.output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        _train(args)
    elif args.command == "evaluate":
        _evaluate(args)
    elif args.command == "select-threshold":
        _select_threshold(args)
    else:
        _export(args)


if __name__ == "__main__":
    main()
