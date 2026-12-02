"""Folders and small file helpers. Every folder can be changed with an environment variable."""

import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
# The environment variables are used by the tests to point at small test data.
PROTOCOLS = Path(os.environ.get("PROJECT_PROTOCOLS", ROOT / "data" / "manifests" / "protocols"))
POOL = Path(os.environ.get("PROJECT_POOL", ROOT / "data" / "manifests" / "nonvulnerable_pool"))
CONFIGS = ROOT / "configs" / "experiments"


def local_dir():
    return Path(os.environ.get("PROJECT_LOCAL_DIR", ROOT / "local"))


def cache_dir():
    """Tokenized data and other files that can be rebuilt. On RunPod set PROJECT_CACHE_DIR=/workspace/cache."""
    return Path(os.environ.get("PROJECT_CACHE_DIR", local_dir() / "cloud" / "cache"))


def output_dir():
    """Results of training runs. On RunPod set PROJECT_OUTPUT_DIR=/workspace/runs."""
    return Path(os.environ.get("PROJECT_OUTPUT_DIR", local_dir() / "cloud" / "runs"))


def external_code_file():
    """Raw BigVul and MegaVul code of the evaluation functions. Never stored in the git repository."""
    default = ROOT / "data" / "external_code.parquet"
    if not default.exists():
        default = local_dir() / "cloud" / "data" / "external_code.parquet"
    return Path(os.environ.get("PROJECT_EXTERNAL_CODE", default))


def short_hash(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def fingerprint(value):
    """Short hash of any JSON-like value. The same value gives the same hash on every system."""
    return short_hash(json.dumps(value, sort_keys=True, separators=(",", ":")))


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def temporary_name(path):
    path = Path(path)
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def replace(source, target, attempts=20):
    """Rename in one step. Windows can refuse for a moment while another program reads the target."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


def write_json(path, value):
    """Write the whole file or nothing, so that a half-written file is never taken as a result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_name(path)
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    replace(temporary, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
