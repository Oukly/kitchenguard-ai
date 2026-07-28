import json
from pathlib import Path

import pytest

from kitchenguard.contact_config import load_contact_config


def valid_config() -> dict[str, object]:
    return {
        "frame_width": 160,
        "frame_height": 120,
        "hand_landmarker": {
            "num_hands": 1,
            "min_hand_detection_confidence": 0.5,
            "min_hand_presence_confidence": 0.5,
            "min_tracking_confidence": 0.5,
        },
        "hand_proxy_padding_px": 3,
        "tracker": {
            "max_distance_px": 30.0,
            "max_missing_frames": 2,
            "ambiguity_margin_px": 3.0,
        },
        "food_container_region": {
            "duplicate_iou_threshold": 0.9,
            "minimum_presence_duration_s": 0.25,
            "max_missing_duration_s": 0.75,
        },
        "minimum_overlap_ratio": 0.05,
        "minimum_contact_duration_s": 0.5,
        "pre_event_s": 0.6,
        "post_event_s": 0.2,
    }


def write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "contact.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loads_complete_contact_configuration(tmp_path: Path) -> None:
    config = load_contact_config(write_config(tmp_path, valid_config()))

    assert config.frame_width == 160
    assert config.food_container_region.duplicate_iou_threshold == 0.9
    assert config.food_container_region.minimum_presence_duration_s == 0.25
    assert config.food_container_region.max_missing_duration_s == 0.75
    assert config.to_dict()["minimum_overlap_ratio"] == 0.05
    assert "food_regions" not in config.to_dict()


def test_requires_food_container_region_configuration(tmp_path: Path) -> None:
    payload = valid_config()
    del payload["food_container_region"]

    with pytest.raises(ValueError, match="food_container_region"):
        load_contact_config(write_config(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("duplicate_iou_threshold", 1.1, "duplicate_iou_threshold"),
        ("minimum_presence_duration_s", -0.1, "minimum_presence_duration_s"),
        ("max_missing_duration_s", -0.1, "max_missing_duration_s"),
    ],
)
def test_rejects_invalid_food_container_region_values(
    tmp_path: Path,
    field: str,
    value: float,
    message: str,
) -> None:
    payload = valid_config()
    region = payload["food_container_region"]
    assert isinstance(region, dict)
    region[field] = value

    with pytest.raises(ValueError, match=message):
        load_contact_config(write_config(tmp_path, payload))


def test_rejects_multiple_hands_for_version_one(tmp_path: Path) -> None:
    payload = valid_config()
    hand_config = payload["hand_landmarker"]
    assert isinstance(hand_config, dict)
    hand_config["num_hands"] = 2

    with pytest.raises(ValueError, match="exactly 1"):
        load_contact_config(write_config(tmp_path, payload))
