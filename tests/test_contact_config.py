import json
from pathlib import Path

import pytest

from kitchenguard.contact_config import load_contact_config


def valid_config() -> dict[str, object]:
    return {
        "frame_width": 160,
        "frame_height": 120,
        "food_regions": [
            {"name": "food", "polygon": [[80, 20], [150, 20], [150, 110], [80, 110]]}
        ],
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
        "minimum_overlap_ratio": 0.05,
        "minimum_contact_duration_s": 0.5,
        "pre_event_s": 0.3,
        "post_event_s": 0.2,
    }


def write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "contact.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loads_complete_contact_configuration(tmp_path: Path) -> None:
    config = load_contact_config(write_config(tmp_path, valid_config()))

    assert config.frame_width == 160
    assert config.food_region.name == "food"
    assert config.hand_landmarker.num_hands == 1
    assert config.tracker.max_missing_frames == 2
    assert config.to_dict()["minimum_overlap_ratio"] == 0.05


def test_requires_exactly_one_food_region(tmp_path: Path) -> None:
    payload = valid_config()
    payload["food_regions"] = []

    with pytest.raises(ValueError, match="exactly one"):
        load_contact_config(write_config(tmp_path, payload))


def test_rejects_out_of_frame_food_region_point(tmp_path: Path) -> None:
    payload = valid_config()
    payload["food_regions"] = [
        {"name": "food", "polygon": [[80, 20], [160, 20], [150, 110]]}
    ]

    with pytest.raises(ValueError, match="outside configured frame"):
        load_contact_config(write_config(tmp_path, payload))


def test_rejects_multiple_hands_for_version_one(tmp_path: Path) -> None:
    payload = valid_config()
    hand_config = payload["hand_landmarker"]
    assert isinstance(hand_config, dict)
    hand_config["num_hands"] = 2

    with pytest.raises(ValueError, match="exactly 1"):
        load_contact_config(write_config(tmp_path, payload))
