"""Pixel geometry for sparse hand landmarks and monitored container regions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.hand_landmarker import NormalizedLandmark
from kitchenguard.types import BoundingBox, Point

FINGERTIP_INDICES = (4, 8, 12, 16, 20)


@dataclass(frozen=True, slots=True)
class HandProxy:
    landmarks_px: tuple[Point, ...]
    proxy_polygon: tuple[Point, ...]
    mask: NDArray[np.uint8]
    box: BoundingBox


def normalized_landmarks_to_pixels(
    landmarks: tuple[NormalizedLandmark, ...],
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[Point, ...]:
    if len(landmarks) != 21:
        raise ValueError("Expected exactly 21 normalized landmarks")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    points: list[Point] = []
    for landmark in landmarks:
        x, y, z = landmark
        if not all(math.isfinite(value) for value in (x, y, z)):
            raise ValueError("Normalized landmarks must contain only finite values")
        pixel_x = min(max(round(x * (frame_width - 1)), 0), frame_width - 1)
        pixel_y = min(max(round(y * (frame_height - 1)), 0), frame_height - 1)
        points.append((pixel_x, pixel_y))
    return tuple(points)


def polygon_mask(
    polygon: tuple[Point, ...],
    *,
    frame_width: int,
    frame_height: int,
) -> NDArray[np.uint8]:
    if len(polygon) < 3:
        raise ValueError("A polygon must contain at least three points")
    mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    return mask


def build_hand_proxy(
    landmarks_px: tuple[Point, ...],
    *,
    frame_width: int,
    frame_height: int,
    padding_px: int,
) -> HandProxy:
    if len(landmarks_px) != 21:
        raise ValueError("Expected exactly 21 pixel landmarks")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    if padding_px < 0:
        raise ValueError("padding_px must be non-negative")
    if any(
        not 0 <= x < frame_width or not 0 <= y < frame_height
        for x, y in landmarks_px
    ):
        raise ValueError("Pixel landmarks must stay inside the frame")
    points = np.asarray(landmarks_px, dtype=np.int32)
    if len(np.unique(points, axis=0)) < 3:
        raise ValueError("Hand proxy requires at least three unique landmark points")
    hull = cv2.convexHull(points)
    mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    if padding_px:
        kernel_size = 2 * padding_px + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cast("NDArray[np.uint8]", cv2.dilate(mask, kernel))
    contours, _hierarchy = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("Could not derive a proxy contour from hand landmarks")
    contour = max(contours, key=cv2.contourArea)
    proxy_polygon = tuple((int(point[0][0]), int(point[0][1])) for point in contour)
    if len(proxy_polygon) < 3:
        raise ValueError("Hand proxy contour must contain at least three points")
    x, y, width, height = cv2.boundingRect(contour)
    return HandProxy(
        landmarks_px=landmarks_px,
        proxy_polygon=proxy_polygon,
        mask=mask,
        box=BoundingBox(x_min=x, y_min=y, x_max=x + width, y_max=y + height),
    )


def hand_region_overlap_ratio(
    hand_proxy_mask: NDArray[np.uint8],
    monitored_region_mask: NDArray[np.uint8],
) -> float:
    if hand_proxy_mask.shape != monitored_region_mask.shape:
        raise ValueError("Hand and monitored-region masks must have the same shape")
    hand_area = int(cv2.countNonZero(hand_proxy_mask))
    if hand_area == 0:
        raise ValueError("Hand proxy mask must have positive area")
    intersection = cv2.bitwise_and(hand_proxy_mask, monitored_region_mask)
    return cv2.countNonZero(intersection) / hand_area


def fingertips_inside_polygon(
    landmarks_px: tuple[Point, ...],
    polygon: tuple[Point, ...],
) -> tuple[int, ...]:
    if len(landmarks_px) != 21:
        raise ValueError("Expected exactly 21 pixel landmarks")
    contour = np.asarray(polygon, dtype=np.int32)
    return tuple(
        index
        for index in FINGERTIP_INDICES
        if cv2.pointPolygonTest(contour, landmarks_px[index], measureDist=False) >= 0
    )
