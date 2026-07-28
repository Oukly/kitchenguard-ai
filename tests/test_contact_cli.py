from pathlib import Path

import pytest

from kitchenguard.contact_cli import build_parser


def test_contact_cli_requires_object_model_and_manifest() -> None:
    parser = build_parser()
    common = [
        "--input",
        "input.mp4",
        "--config",
        "contact.json",
        "--model",
        "hand.task",
        "--output",
        "run",
    ]

    with pytest.raises(SystemExit):
        parser.parse_args(common)
    with pytest.raises(SystemExit):
        parser.parse_args([*common, "--object-model", "detector.onnx"])

    parsed = parser.parse_args(
        [
            *common,
            "--object-model",
            "detector.onnx",
            "--object-manifest",
            "detector.json",
        ]
    )
    assert parsed.object_model == Path("detector.onnx")
    assert parsed.object_manifest == Path("detector.json")
