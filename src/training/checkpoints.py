"""Check, prepare and reduce Trainer checkpoints. Standard library only, so it also works for the export script.

A run keeps at most two checkpoints: the latest one (needed to continue) and the best one by validation score
(needed at the end). Only the latest one needs the optimizer state.
"""

import json
import os
import re
import shutil
import struct
import zipfile
from pathlib import Path

RESUME_FILES = ["trainer_state.json", "model.safetensors", "optimizer.pt", "scheduler.pt"]
OPTIMIZER_FILES = ["optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"]


def step_of(path):
    match = re.fullmatch(r"checkpoint-(\d+)", Path(path).name)
    return int(match.group(1)) if match else None


def all_checkpoints(folder):
    folder = Path(folder)
    found = [p for p in folder.iterdir() if p.is_dir() and step_of(p) is not None] if folder.exists() else []
    return sorted(found, key=step_of)


def complete_safetensors(path):
    """True if the file is as long as its own header says."""
    try:
        with open(path, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if length > 100_000_000:
                return False
            header = json.loads(handle.read(length))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return Path(path).stat().st_size == 8 + length + end
    except (OSError, ValueError, KeyError, struct.error):
        return False


def read_state(checkpoint):
    try:
        return json.loads((Path(checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def can_resume(checkpoint):
    """True if everything needed to continue training is present and not cut off."""
    checkpoint = Path(checkpoint)
    if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in RESUME_FILES):
        return False
    if not list(checkpoint.glob("rng_state*.pth")):
        return False
    return read_state(checkpoint) is not None and complete_safetensors(checkpoint / "model.safetensors") and zipfile.is_zipfile(checkpoint / "optimizer.pt")


def best_of(folder, latest):
    """The folder of the best checkpoint named by `latest`, in the current location. None if there is no best yet."""
    state = read_state(latest) or {}
    saved = state.get("best_model_checkpoint")
    if not saved:
        return None
    return Path(folder) / re.split(r"[\\/]", saved)[-1]


def prepare_resume(folder):
    """Find the checkpoint to continue from, or None to start again.

    - Cut-off checkpoints (the machine stopped while saving) are removed.
    - The path of the best checkpoint is rewritten, so that results moved to another machine or folder still work.
    - If the best checkpoint is lost, the run starts again, because continuing would silently give another model.
    Returns (checkpoint or None, note).
    """
    found = all_checkpoints(folder)
    for path in reversed(found):
        if can_resume(path):
            best = best_of(folder, path)
            if best is not None and not complete_safetensors(best / "model.safetensors"):
                for other in found:
                    shutil.rmtree(other, ignore_errors=True)
                return None, "the best checkpoint was missing; started again"
            if best is not None:
                state = read_state(path)
                if state["best_model_checkpoint"] != str(best):
                    state["best_model_checkpoint"] = str(best)
                    temporary = path / "trainer_state.json.tmp"
                    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    os.replace(temporary, path / "trainer_state.json")
            for later in found:
                if step_of(later) > step_of(path):
                    shutil.rmtree(later, ignore_errors=True)
            return path, None
    for other in found:
        shutil.rmtree(other, ignore_errors=True)
    return None, "no complete checkpoint; started again" if found else None


def strip_older(folder):
    """Remove optimizer files from every checkpoint except the latest. Called after a save has finished."""
    found = all_checkpoints(folder)
    for path in found[:-1]:
        for name in OPTIMIZER_FILES:
            (path / name).unlink(missing_ok=True)
        for extra in path.glob("rng_state*.pth"):
            extra.unlink(missing_ok=True)


def restore_budget_model(folder):
    """If the machine stopped while the second best model was replaced, put the previous one back."""
    folder = Path(folder)
    current, old = folder / "model", folder / "model.old"
    if not current.exists() and old.exists():
        os.replace(old, current)
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(folder / "model.tmp", ignore_errors=True)
