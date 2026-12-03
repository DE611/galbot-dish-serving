"""Paths stored in serving checkpoints and rollout records."""

import filecmp
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

SERVING = Path("checkpoints/serving")
BASE = SERVING / "smolvla" / "supervised.pt"


def visual(name):
    return None if name == "smolvla" else SERVING / name / "visual.pt"


# Older weights and rollout JSONs identify these same frozen policies by their training paths.
_LEGACY = {
    BASE: Path("runs/wrist_44/supervised.pt"),
    visual("act"): Path("runs/baselines_47/act/visual.pt"),
    visual("diffusion"): Path("runs/baselines_47/diffusion/visual.pt"),
}


def stored_path(path):
    resolved = Path(path).resolve()
    if resolved.is_relative_to(PROJECT):
        return str(resolved.relative_to(PROJECT))
    return str(resolved)


def same_artifact(recorded, expected):
    if recorded is None or expected is None:
        return recorded is None and expected is None
    source = Path(recorded)
    target = Path(expected).resolve()
    if (PROJECT / source).resolve() == target:
        return True
    if not target.is_relative_to(PROJECT) or not target.is_file():
        return False
    relative = target.relative_to(PROJECT)
    if relative.parts[0] not in {"runs", "checkpoints"}:
        return False
    for candidate in (relative, _LEGACY.get(relative)):
        if candidate is None:
            continue
        if source == candidate or (source.is_absolute() and source.parts[-len(candidate.parts):] == candidate.parts):
            original = PROJECT / source
            return not original.exists() or filecmp.cmp(original, target, shallow=False)
    return False
