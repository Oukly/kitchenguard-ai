"""Load polygonal zones, test membership, and render zone overlays."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.types import Centroid, Point

type BGRColor = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Zone:
    """A named polygon in image-pixel coordinates."""

    name: str
    polygon: tuple[Point, ...]
    color_bgr: BGRColor

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Zone name must not be empty")
        if len(self.polygon) < 3:
            raise ValueError(f"Zone {self.name!r} must contain at least three points")
        if any(not 0 <= channel <= 255 for channel in self.color_bgr):
            raise ValueError(f"Zone {self.name!r} has an invalid BGR color")


@dataclass(frozen=True, slots=True)
class ZoneConfig:
    """Zones associated with one fixed video resolution."""

    frame_width: int
    frame_height: int
    zones: tuple[Zone, ...]

    def __post_init__(self) -> None:
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("Configured frame dimensions must be positive")
        if not self.zones:
            raise ValueError("Zone configuration must contain at least one zone")

        names = [zone.name for zone in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("Zone names must be unique")

        for zone in self.zones:
            for x, y in zone.polygon:
                if not 0 <= x < self.frame_width or not 0 <= y < self.frame_height:
                    message = (
                        f"Point {(x, y)} in zone {zone.name!r} is outside configured "
                        f"frame {self.frame_width}x{self.frame_height}"
                    )
                    raise ValueError(message)

    def by_name(self, name: str) -> Zone:
        for zone in self.zones:
            if zone.name == name:
                return zone
        raise KeyError(f"Unknown zone: {name}")


@dataclass(frozen=True, slots=True)
class OverlayReport:
    input_path: Path
    output_path: Path
    frame_count: int
    fps: float
    width: int
    height: int
    zone_count: int


def _require_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return cast("dict[str, object]", value)


def _require_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer")
    return value


def _parse_point(value: object, context: str) -> Point:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{context} must be a two-item [x, y] array")
    return _require_int(value[0], f"{context}.x"), _require_int(value[1], f"{context}.y")


def _parse_color(value: object, context: str) -> BGRColor:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{context} must be a three-item BGR array")
    channels = tuple(_require_int(channel, context) for channel in value)
    return cast("BGRColor", channels)


def _parse_zone(value: object, index: int) -> Zone:
    raw_zone = _require_mapping(value, f"zones[{index}]")
    name = raw_zone.get("name")
    if not isinstance(name, str):
        raise ValueError(f"zones[{index}].name must be a string")

    raw_polygon = raw_zone.get("polygon")
    if not isinstance(raw_polygon, list):
        raise ValueError(f"zones[{index}].polygon must be an array")
    polygon = tuple(
        _parse_point(point, f"zones[{index}].polygon[{point_index}]")
        for point_index, point in enumerate(raw_polygon)
    )
    color = _parse_color(raw_zone.get("color_bgr"), f"zones[{index}].color_bgr")
    return Zone(name=name, polygon=polygon, color_bgr=color)


def load_zone_config(path: Path) -> ZoneConfig:
    """Load and validate a zone configuration from JSON."""
    try:
        raw_data: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Zone configuration not found: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in zone configuration {path}: {error}") from error

    data = _require_mapping(raw_data, "root")
    width = _require_int(data.get("frame_width"), "frame_width")
    height = _require_int(data.get("frame_height"), "frame_height")
    raw_zones = data.get("zones")
    if not isinstance(raw_zones, list):
        raise ValueError("zones must be an array")

    return ZoneConfig(
        frame_width=width,
        frame_height=height,
        zones=tuple(_parse_zone(zone, index) for index, zone in enumerate(raw_zones)),
    )


def contains_point(zone: Zone, point: Point | Centroid) -> bool:
    """Return true when a point is inside or on the boundary of a zone."""
    contour = np.asarray(zone.polygon, dtype=np.int32)
    result = cv2.pointPolygonTest(contour, point, measureDist=False)
    return result >= 0


def validate_frame_size(frame: NDArray[np.uint8], config: ZoneConfig) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected a BGR frame with shape (H, W, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 BGR frame, got dtype {frame.dtype}")
    height, width = frame.shape[:2]
    if (width, height) != (config.frame_width, config.frame_height):
        message = (
            f"Video frame is {width}x{height}, but zone configuration requires "
            f"{config.frame_width}x{config.frame_height}"
        )
        raise ValueError(message)


def draw_zones(
    frame: NDArray[np.uint8],
    config: ZoneConfig,
    *,
    fill_alpha: float = 0.18,
) -> NDArray[np.uint8]:
    """Return a copy of a BGR frame with labeled zone overlays."""
    validate_frame_size(frame, config)
    if not 0.0 <= fill_alpha <= 1.0:
        raise ValueError("fill_alpha must be between 0 and 1")

    annotated = frame.copy()
    fill_layer = frame.copy()
    for zone in config.zones:
        polygon = np.asarray(zone.polygon, dtype=np.int32)
        cv2.fillPoly(fill_layer, [polygon], zone.color_bgr)

    cv2.addWeighted(fill_layer, fill_alpha, annotated, 1.0 - fill_alpha, 0.0, annotated)

    for zone in config.zones:
        polygon = np.asarray(zone.polygon, dtype=np.int32)
        cv2.polylines(annotated, [polygon], isClosed=True, color=zone.color_bgr, thickness=2)
        label_x, label_y = zone.polygon[0]
        cv2.putText(
            annotated,
            zone.name,
            (label_x + 6, max(label_y - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            zone.color_bgr,
            2,
            cv2.LINE_AA,
        )
    return annotated


def render_zone_video(
    input_path: Path,
    config_path: Path,
    output_path: Path,
) -> OverlayReport:
    """Render configured zones over every frame of an input video."""
    config = load_zone_config(config_path)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    writer: cv2.VideoWriter | None = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            raise RuntimeError(f"Input video reported invalid FPS: {fps}")
        if (width, height) != (config.frame_width, config.frame_height):
            message = (
                f"Input video is {width}x{height}, but zone configuration requires "
                f"{config.frame_width}x{config.frame_height}"
            )
            raise ValueError(message)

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
        while True:
            readable, frame = capture.read()
            if not readable:
                break
            typed_frame = cast("NDArray[np.uint8]", frame)
            writer.write(draw_zones(typed_frame, config))
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    return OverlayReport(
        input_path=input_path,
        output_path=output_path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        zone_count=len(config.zones),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--config", type=Path, required=True, help="Zone JSON configuration")
    parser.add_argument("--output", type=Path, required=True, help="Annotated MP4 output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = render_zone_video(args.input, args.config, args.output)
    print(
        "zone_overlay"
        f" input={report.input_path}"
        f" output={report.output_path}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" size={report.width}x{report.height}"
        f" zones={report.zone_count}"
    )


if __name__ == "__main__":
    main()
