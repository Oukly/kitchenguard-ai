"""Shared, conservative preparation of recorded-video run outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RunPaths:
    output_dir: Path
    annotated_video: Path
    events_jsonl: Path
    clips_dir: Path
    run_summary: Path

    @classmethod
    def from_output_dir(cls, output_dir: Path) -> RunPaths:
        return cls(
            output_dir=output_dir,
            annotated_video=output_dir / "annotated.mp4",
            events_jsonl=output_dir / "events.jsonl",
            clips_dir=output_dir / "clips",
            run_summary=output_dir / "run_summary.json",
        )


def prepare_output(paths: RunPaths, *, overwrite: bool) -> None:
    """Prepare only known generated files and preserve unrelated user content."""
    known_files = (paths.annotated_video, paths.events_jsonl, paths.run_summary)
    known_clip_files: tuple[Path, ...] = ()
    if paths.clips_dir.exists():
        known_clip_files = tuple(paths.clips_dir.glob("event_[0-9][0-9][0-9][0-9].*"))
    conflicts = tuple(path for path in (*known_files, *known_clip_files) if path.exists())
    if conflicts and not overwrite:
        joined = ", ".join(str(path) for path in conflicts)
        raise FileExistsError(
            f"Run outputs already exist: {joined}. Choose another output or pass --overwrite."
        )
    if overwrite:
        for path in conflicts:
            if path.is_file():
                path.unlink()
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.clips_dir.mkdir(parents=True, exist_ok=True)
