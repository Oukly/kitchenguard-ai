"""Extract a reference frame and optional HSV sample from a staged real video."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.synthetic_fixture import inspect_video

type ColorTriplet = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    input_path: Path
    output_path: Path
    frame_index: int
    frame_count: int
    fps: float
    width: int
    height: int
    sample_point: tuple[int, int] | None
    sample_bgr: ColorTriplet | None
    sample_hsv: ColorTriplet | None

    @property
    def timestamp_s(self) -> float:
        return self.frame_index / self.fps


def extract_calibration_frame(
    input_path: Path,
    output_path: Path,
    *,
    frame_index: int,
    sample_point: tuple[int, int] | None = None,
) -> CalibrationReport:
    """Save one unannotated frame and optionally report one pixel in BGR/HSV."""
    video = inspect_video(input_path)
    if not 0 <= frame_index < video.frame_count:
        raise ValueError(
            f"frame_index must be between 0 and {video.frame_count - 1}, got {frame_index}"
        )
    if sample_point is not None:
        x, y = sample_point
        if not 0 <= x < video.width or not 0 <= y < video.height:
            raise ValueError(
                f"Sample point {(x, y)} is outside video frame {video.width}x{video.height}"
            )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        readable, frame = capture.read()
    finally:
        capture.release()
    if not readable:
        raise RuntimeError(f"Could not read frame {frame_index} from {input_path}")

    typed_frame = cast("NDArray[np.uint8]", frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), typed_frame):
        raise RuntimeError(f"Could not write calibration frame: {output_path}")

    sample_bgr: ColorTriplet | None = None
    sample_hsv: ColorTriplet | None = None
    if sample_point is not None:
        x, y = sample_point
        bgr_pixel = typed_frame[y, x]
        hsv_frame = cv2.cvtColor(typed_frame, cv2.COLOR_BGR2HSV)
        hsv_pixel = hsv_frame[y, x]
        sample_bgr = (
            int(bgr_pixel[0]),
            int(bgr_pixel[1]),
            int(bgr_pixel[2]),
        )
        sample_hsv = (
            int(hsv_pixel[0]),
            int(hsv_pixel[1]),
            int(hsv_pixel[2]),
        )

    return CalibrationReport(
        input_path=input_path,
        output_path=output_path,
        frame_index=frame_index,
        frame_count=video.frame_count,
        fps=video.fps,
        width=video.width,
        height=video.height,
        sample_point=sample_point,
        sample_bgr=sample_bgr,
        sample_hsv=sample_hsv,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Staged recorded video")
    parser.add_argument("--output", type=Path, required=True, help="Reference image output")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--sample-x", type=int)
    parser.add_argument("--sample-y", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if (args.sample_x is None) != (args.sample_y is None):
        raise SystemExit("--sample-x and --sample-y must be provided together")
    sample_point = (
        None
        if args.sample_x is None
        else (args.sample_x, args.sample_y)
    )
    report = extract_calibration_frame(
        args.input,
        args.output,
        frame_index=args.frame_index,
        sample_point=sample_point,
    )
    print(
        "calibration_frame"
        f" input={report.input_path}"
        f" output={report.output_path}"
        f" frame={report.frame_index}"
        f" timestamp_s={report.timestamp_s:.3f}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.3f}"
        f" size={report.width}x{report.height}"
    )
    if report.sample_point is not None:
        print(
            "pixel_sample"
            f" point={report.sample_point}"
            f" bgr={report.sample_bgr}"
            f" hsv={report.sample_hsv}"
        )


if __name__ == "__main__":
    main()
