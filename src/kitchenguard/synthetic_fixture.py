"""Generate the deterministic recorded-video fixture used by the MVP."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.types import Point

FRAME_WIDTH: Final = 640
FRAME_HEIGHT: Final = 360
FRAME_COUNT: Final = 120
FPS: Final = 10.0
TARGET_RADIUS: Final = 18
TARGET_BGR: Final = (0, 255, 0)
BACKGROUND_BGR: Final = (32, 32, 32)

# The target starts outside both future zones, crosses the source area
# (x=80..240), leaves it, then crosses the preparation area (x=400..560).
PATH_KEYFRAMES: Final[tuple[tuple[int, Point], ...]] = (
    (0, (30, 180)),
    (20, (50, 180)),
    (35, (120, 180)),
    (50, (210, 180)),
    (70, (330, 180)),
    (85, (380, 180)),
    (95, (440, 180)),
    (119, (520, 180)),
)


@dataclass(frozen=True, slots=True)
class FixtureReport:
    """Observable properties read back from a generated fixture."""

    path: Path
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps


def target_center(frame_index: int) -> Point:
    """Interpolate the target center at a zero-based frame index."""
    if not 0 <= frame_index < FRAME_COUNT:
        raise ValueError(f"frame_index must be between 0 and {FRAME_COUNT - 1}")

    for (start_frame, start), (end_frame, end) in zip(
        PATH_KEYFRAMES,
        PATH_KEYFRAMES[1:],
        strict=False,
    ):
        if start_frame <= frame_index <= end_frame:
            span = end_frame - start_frame
            progress = (frame_index - start_frame) / span
            x = round(start[0] + progress * (end[0] - start[0]))
            y = round(start[1] + progress * (end[1] - start[1]))
            return x, y

    raise RuntimeError(f"No keyframe segment contains frame {frame_index}")


def render_frame(frame_index: int) -> NDArray[np.uint8]:
    """Render one fixture frame as an OpenCV BGR image."""
    frame = np.full(
        (FRAME_HEIGHT, FRAME_WIDTH, 3),
        BACKGROUND_BGR,
        dtype=np.uint8,
    )
    cv2.circle(frame, target_center(frame_index), TARGET_RADIUS, TARGET_BGR, thickness=-1)
    cv2.putText(
        frame,
        f"synthetic fixture | frame {frame_index:03d}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )
    return frame


def inspect_video(path: Path) -> FixtureReport:
    """Read a video fully and return observed metadata."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open generated fixture: {path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = 0
        while True:
            readable, _frame = capture.read()
            if not readable:
                break
            frame_count += 1
    finally:
        capture.release()

    if fps <= 0:
        raise RuntimeError(f"Generated fixture reported invalid FPS: {fps}")

    return FixtureReport(
        path=path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
    )


def generate_fixture(output_path: Path) -> FixtureReport:
    """Write the fixture, reopen it, and return its observed properties."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        FPS,
        (FRAME_WIDTH, FRAME_HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4V video writer for: {output_path}")

    try:
        for frame_index in range(FRAME_COUNT):
            writer.write(render_frame(frame_index))
    finally:
        writer.release()

    report = inspect_video(output_path)
    expected = (FRAME_COUNT, FPS, FRAME_WIDTH, FRAME_HEIGHT)
    observed = (report.frame_count, report.fps, report.width, report.height)
    if observed != expected:
        message = f"Generated fixture metadata mismatch: expected={expected}, observed={observed}"
        raise RuntimeError(message)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/fixtures/demo.mp4"),
        help="Path for the generated MP4 fixture",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = generate_fixture(args.output)
    print(
        "generated_fixture"
        f" path={report.path}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" size={report.width}x{report.height}"
        f" duration_s={report.duration_s:.1f}"
    )


if __name__ == "__main__":
    main()
