"""Shared coordinate and detection types.

Image coordinates use x to the right and y downward. Bounding boxes use
half-open XYXY coordinates, so x_max and y_max are excluded.
"""

from dataclasses import dataclass

type Point = tuple[int, int]
type Centroid = tuple[float, float]


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An axis-aligned bounding box in half-open XYXY format."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def __post_init__(self) -> None:
        if self.x_min < 0 or self.y_min < 0:
            raise ValueError("Bounding-box minimum coordinates must be non-negative")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("Bounding box must have positive width and height")

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    @property
    def centroid(self) -> Centroid:
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )


@dataclass(frozen=True, slots=True)
class Detection:
    """A neutral frame-level detection without an invented confidence score."""

    box: BoundingBox
    label: str = "colored_target"

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("Detection label must not be empty")
