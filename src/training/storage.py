"""How much disk a job needs and how much is free. Standard library only.

On a rented Pod the volume has a fixed size (for example 40 GB). The file system can report more free space than that,
so set PROJECT_VOLUME_ROOT (for example /workspace) and PROJECT_VOLUME_GB (for example 40): free space is then also
limited to that size minus everything stored under the root.
"""

import os
import shutil
import time
from pathlib import Path

GB = 1e9
# Measured: one CodeBERT checkpoint with optimizer state is 1.5 GB, the model alone 0.5 GB.
CHECKPOINT_GB = 1.5
MODEL_GB = 0.5
# While a checkpoint is saved: the best one without optimizer, the previous latest one and the new one.
CHECKPOINT_PEAK_GB = MODEL_GB + 2 * CHECKPOINT_GB
# The second best model: the current copy and the new one.
BUDGET_MODEL_PEAK_GB = 2 * MODEL_GB
LLM_WEIGHTS_GB = 15.3
CLASSES = 90


def folder_bytes(folder):
    total = 0
    for base, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


_used = {}


def volume_used_bytes(root, seconds=20):
    """folder_bytes of the volume, remembered for a short time because it walks many files."""
    when, size = _used.get(str(root), (0.0, 0))
    if time.time() - when > seconds:
        size = folder_bytes(root)
        _used[str(root)] = (time.time(), size)
    return size


def existing_parent(path):
    path = Path(path)
    while not path.exists():
        path = path.parent
    return path


def free_gb(path, volume_root=None, volume_gb=None):
    """Free space for files under `path`."""
    free = shutil.disk_usage(existing_parent(path)).free / GB
    volume_root = volume_root or os.environ.get("PROJECT_VOLUME_ROOT")
    volume_gb = volume_gb or float(os.environ.get("PROJECT_VOLUME_GB", 0) or 0)
    if volume_root and volume_gb and Path(volume_root).exists():
        try:
            Path(path).resolve().relative_to(Path(volume_root).resolve())
        except ValueError:
            return free
        free = min(free, volume_gb - volume_used_bytes(volume_root) / GB)
    return free


def output_gb(counts, keep_model=False, second_checkpoint=False):
    """Disk used by a finished run: predictions (identifiers and probabilities) and the kept model."""
    evaluated = counts.get("val", 0) + counts.get("test", 0) + counts.get("external", 0)
    size = evaluated * (CLASSES * 2 + 40) * (2 if second_checkpoint else 1)
    size += (counts.get("unlabeled", 0) + counts.get("pool", 0)) * (CLASSES * 4 + 20)
    return size / GB + (MODEL_GB if keep_model else 0) + 0.005


def job_peak_gb(config, counts):
    """The most disk one run needs while it works."""
    if config["method"] == "llm":
        return 0.05
    second = bool(config.get("validation_budget_checkpoint")) and config.get("label_fraction", 1) < 1
    return CHECKPOINT_PEAK_GB + (BUDGET_MODEL_PEAK_GB if second else 0) + output_gb(counts, config.get("keep_model"), second)


def require(path, need_gb, margin_gb=1.0, what="this job"):
    free = free_gb(path)
    if free < need_gb + margin_gb:
        raise RuntimeError(f"Not enough disk for {what}: {free:.1f} GB free, {need_gb:.1f} GB needed and {margin_gb:.1f} GB margin. Download verified results and use cleanup.py.")
    return free
