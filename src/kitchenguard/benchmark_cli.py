"""Benchmark PyTorch and ONNX detector runtimes on identical recorded frames."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import psutil
from numpy.typing import NDArray

from kitchenguard.learned_detector import (
    OnnxDetector,
    UltralyticsDetector,
)
from kitchenguard.model_manifest import load_model_manifest, sha256_file


@dataclass(frozen=True, slots=True)
class RuntimeSpec:
    name: str
    factory: Callable[[], OnnxDetector | UltralyticsDetector]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.fmean(values), 6),
        "p50_ms": round(statistics.median(values), 6),
        "p95_ms": round(_percentile(values, 0.95), 6),
    }


def _iter_frames(
    input_path: Path,
    limit: int,
) -> Iterator[tuple[NDArray[np.uint8], float]]:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open benchmark video: {input_path}")
    frame_count = 0
    try:
        while frame_count < limit:
            decode_started = time.perf_counter()
            readable, frame = capture.read()
            decode_ms = (time.perf_counter() - decode_started) * 1000
            if not readable:
                break
            frame_count += 1
            yield cast("NDArray[np.uint8]", frame), decode_ms
    finally:
        capture.release()
    if frame_count < limit:
        raise ValueError(
            f"Benchmark requires {limit} readable frames, found {frame_count}"
        )


def benchmark_runtime(
    spec: RuntimeSpec,
    input_path: Path,
    *,
    measured_frames: int,
    warmup_frames: int,
    measured_runs: int,
) -> dict[str, object]:
    detector = spec.factory()
    for frame, _decode_ms in _iter_frames(input_path, warmup_frames):
        detector.detect(frame)
    process = psutil.Process()
    raw_runs: list[dict[str, object]] = []
    for run_index in range(measured_runs):
        preprocess: list[float] = []
        inference: list[float] = []
        postprocess: list[float] = []
        decode: list[float] = []
        detector_total: list[float] = []
        total: list[float] = []
        detection_count = 0
        peak_rss = process.memory_info().rss
        started = time.perf_counter()
        for frame, decode_ms in _iter_frames(input_path, measured_frames):
            frame_started = time.perf_counter()
            detection_count += len(detector.detect(frame))
            detector_elapsed = (time.perf_counter() - frame_started) * 1000
            decode.append(decode_ms)
            detector_total.append(detector_elapsed)
            total.append(decode_ms + detector_elapsed)
            preprocess.append(detector.last_timing.preprocess_ms)
            inference.append(detector.last_timing.inference_ms)
            postprocess.append(detector.last_timing.postprocess_ms)
            peak_rss = max(peak_rss, process.memory_info().rss)
        elapsed = time.perf_counter() - started
        raw_runs.append(
            {
                "run_index": run_index,
                "frames": measured_frames,
                "detections": detection_count,
                "elapsed_s": elapsed,
                "fps": measured_frames / elapsed,
                "peak_rss_bytes": peak_rss,
                "preprocess_ms": preprocess,
                "inference_ms": inference,
                "postprocess_ms": postprocess,
                "decode_ms": decode,
                "detector_ms": detector_total,
                "end_to_end_ms": total,
            }
        )
    combined = {
        key: [
            float(value)
            for run in raw_runs
            for value in cast(list[float], run[key])
        ]
        for key in (
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
            "decode_ms",
            "detector_ms",
            "end_to_end_ms",
        )
    }
    return {
        "runtime": spec.name,
        "summary": {
            key: _summary(values) for key, values in combined.items()
        },
        "mean_fps": statistics.fmean(
            cast(float, run["fps"]) for run in raw_runs
        ),
        "peak_rss_bytes": max(
            cast(int, run["peak_rss_bytes"]) for run in raw_runs
        ),
        "runs": raw_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pt", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = load_model_manifest(args.manifest)
    specs = (
        RuntimeSpec(
            "pytorch_cpu",
            lambda: UltralyticsDetector(
                args.pt,
                args.manifest,
                device="cpu",
            ),
        ),
        RuntimeSpec(
            "pytorch_mps",
            lambda: UltralyticsDetector(
                args.pt,
                args.manifest,
                device="mps",
            ),
        ),
        RuntimeSpec(
            "python_onnxruntime_cpu",
            lambda: OnnxDetector(args.onnx, args.manifest),
        ),
    )
    results = [
        benchmark_runtime(
            spec,
            args.input,
            measured_frames=args.frames,
            warmup_frames=args.warmup_frames,
            measured_runs=args.runs,
        )
        for spec in specs
    ]
    report = {
        "schema_version": 1,
        "input_video": str(args.input),
        "input_video_sha256": sha256_file(args.input),
        "frames_per_run": args.frames,
        "warmup_frames": args.warmup_frames,
        "measured_runs": args.runs,
        "model_manifest": manifest.to_dict(),
        "artifacts": {
            "pytorch_sha256": sha256_file(args.pt),
            "onnx_sha256": sha256_file(args.onnx),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "opencv": cv2.__version__,
            "torch": version("torch"),
            "onnxruntime": version("onnxruntime"),
            "ultralytics": version("ultralytics"),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"benchmark_complete output={args.output}")


if __name__ == "__main__":
    main()
