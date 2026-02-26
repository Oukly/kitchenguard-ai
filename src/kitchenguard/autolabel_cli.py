"""Auto-label KitchenGuard target frames locally with Grounding DINO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kitchenguard.autolabel import (
    GroundingDinoAutoLabelDetector,
    run_autolabel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        required=True,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    detector = GroundingDinoAutoLabelDetector(device=args.device)
    report = run_autolabel(
        args.images,
        args.output,
        detector,
        split=args.split,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "images": report["images"],
                "labels_by_class": report["labels_by_class"],
                "requires_human_review": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
