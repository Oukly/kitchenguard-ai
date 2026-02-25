"""Replaceable detector interface and deterministic HSV baseline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.types import BoundingBox, Detection

type HSVTriplet = tuple[int, int, int]


class Detector(Protocol):
    """Small interface consumed by the future tracker and pipeline."""

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        """Return neutral detections for one BGR frame."""
        ...


@dataclass(frozen=True, slots=True)
class HSVDetectorConfig:
    """Fixed HSV and morphology settings for the synthetic green target."""

    lower_hsv: HSVTriplet = (45, 120, 120)
    upper_hsv: HSVTriplet = (85, 255, 255)
    min_area_px: float = 300.0
    opening_kernel_size: int = 3
    closing_kernel_size: int = 5

    def __post_init__(self) -> None:
        channel_maxima = (179, 255, 255)
        for index, (lower, upper, maximum) in enumerate(
            zip(self.lower_hsv, self.upper_hsv, channel_maxima, strict=True)
        ):
            if not 0 <= lower <= upper <= maximum:
                raise ValueError(f"Invalid HSV bounds for channel {index}: {lower}..{upper}")
        if self.min_area_px <= 0:
            raise ValueError("min_area_px must be positive")
        for name, size in (
            ("opening_kernel_size", self.opening_kernel_size),
            ("closing_kernel_size", self.closing_kernel_size),
        ):
            if size <= 0 or size % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")


@dataclass(frozen=True, slots=True)
class DetectionVideoReport:
    input_path: Path
    output_path: Path
    frame_count: int
    fps: float
    width: int
    height: int
    exactly_one_frames: int
    zero_detection_frames: int
    multiple_detection_frames: int
    total_detections: int


def _validate_bgr_frame(frame: NDArray[np.uint8]) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected a BGR frame with shape (H, W, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 BGR frame, got dtype {frame.dtype}")


class HSVColorDetector:
    """Detect color-thresholded regions; this is not a learned model."""

    def __init__(self, config: HSVDetectorConfig | None = None) -> None:
        self.config = config or HSVDetectorConfig()
        self._opening_kernel = np.ones(
            (self.config.opening_kernel_size, self.config.opening_kernel_size),
            dtype=np.uint8,
        )
        self._closing_kernel = np.ones(
            (self.config.closing_kernel_size, self.config.closing_kernel_size),
            dtype=np.uint8,
        )

    def build_mask(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return the cleaned binary mask used to make detections."""
        _validate_bgr_frame(frame)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.asarray(self.config.lower_hsv, dtype=np.uint8),
            np.asarray(self.config.upper_hsv, dtype=np.uint8),
        )
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._opening_kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self._closing_kernel)
        return cast("NDArray[np.uint8]", closed)

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        """Return deterministic boxes for sufficiently large HSV regions."""
        mask = self.build_mask(frame)
        contours, _hierarchy = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        detections: list[Detection] = []
        for contour in contours:
            if cv2.contourArea(contour) < self.config.min_area_px:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            detections.append(
                Detection(
                    box=BoundingBox(
                        x_min=x,
                        y_min=y,
                        x_max=x + width,
                        y_max=y + height,
                    )
                )
            )

        return sorted(
            detections,
            key=lambda detection: (
                detection.box.x_min,
                detection.box.y_min,
                detection.box.x_max,
                detection.box.y_max,
            ),
        )


def draw_detections(
    frame: NDArray[np.uint8],
    detections: list[Detection],
) -> NDArray[np.uint8]:
    """Return a frame copy annotated with neutral boxes and centroids."""
    _validate_bgr_frame(frame)
    annotated = frame.copy()
    color = (255, 0, 255)
    for detection in detections:
        box = detection.box
        cv2.rectangle(
            annotated,
            (box.x_min, box.y_min),
            (box.x_max - 1, box.y_max - 1),
            color,
            2,
        )
        center_x, center_y = box.centroid
        center = (round(center_x), round(center_y))
        cv2.circle(annotated, center, 4, color, thickness=-1)
        cv2.putText(
            annotated,
            detection.label,
            (box.x_min, max(box.y_min - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def render_detection_video(
    input_path: Path,
    output_path: Path,
    detector: Detector,
) -> DetectionVideoReport:
    """Detect and annotate every frame while recording observable counts."""
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    writer: cv2.VideoWriter | None = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(
                f"Input video reported invalid metadata: fps={fps}, size={width}x{height}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open MP4V video writer for: {output_path}")

        frame_count = 0
        exactly_one_frames = 0
        zero_detection_frames = 0
        multiple_detection_frames = 0
        total_detections = 0

        while True:
            readable, frame = capture.read()
            if not readable:
                break
            typed_frame = cast("NDArray[np.uint8]", frame)
            detections = detector.detect(typed_frame)
            detection_count = len(detections)
            total_detections += detection_count
            if detection_count == 0:
                zero_detection_frames += 1
            elif detection_count == 1:
                exactly_one_frames += 1
            else:
                multiple_detection_frames += 1

            writer.write(draw_detections(typed_frame, detections))
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")

    return DetectionVideoReport(
        input_path=input_path,
        output_path=output_path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        exactly_one_frames=exactly_one_frames,
        zero_detection_frames=zero_detection_frames,
        multiple_detection_frames=multiple_detection_frames,
        total_detections=total_detections,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--output", type=Path, required=True, help="Annotated MP4 output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = render_detection_video(args.input, args.output, HSVColorDetector())
    print(
        "detection_overlay"
        f" input={report.input_path}"
        f" output={report.output_path}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" size={report.width}x{report.height}"
        f" exactly_one={report.exactly_one_frames}"
        f" zero={report.zero_detection_frames}"
        f" multiple={report.multiple_detection_frames}"
        f" total_detections={report.total_detections}"
    )


if __name__ == "__main__":
    main()
