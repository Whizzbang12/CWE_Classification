"""Build the private file with the BigVul and MegaVul code of the external evaluation functions.

  python src/data_preparation/build_package.py [--output data/external_code.parquet]

The training code reads this file (training/sources.py, setting PROJECT_EXTERNAL_CODE) to score the external sets.
The functions are taken from the local data quality cache (src/data_quality, setting PROJECT_LOCAL_DIR) and checked by hash.

PRIVATE USE ONLY. The file holds functions from BigVul (repository licence: MIT) and MegaVul (repository licence: GPL-3.0).
The functions come from open-source projects with their own licences. Do not commit, publish or share the file
(it is ignored by git). The original program of the study also packed code, grid and manifests into a ZIP file for a rented
machine. That packaging is not part of this repository.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_quality"))
sys.path.insert(0, str(HERE.parent))

import pandas as pd

from training import paths, protocols


def external_code(path):
    """The code of all external evaluation functions of every protocol, taken from the local cache and checked by hash."""
    import common

    wanted = pd.concat(protocols.Protocol(p.name).role("external") for p in sorted(paths.PROTOCOLS.iterdir())).drop_duplicates("code_id")
    frames = pd.concat(common.vulnerable(name, columns=["code_id", "func"]) for name in ["bigvul", "megavul"]).drop_duplicates("code_id")
    table = wanted[["code_id", "source"]].merge(frames, on="code_id", how="left")
    assert table.func.notna().all(), "some external functions are not in the cache"
    assert all(paths.short_hash(f) == c for f, c in zip(table.func, table.code_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, compression="zstd")
    return len(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(Path(os.environ.get("PROJECT_EXTERNAL_CODE", paths.ROOT / "data" / "external_code.parquet"))))
    args = parser.parse_args(argv)
    output = Path(args.output)
    number = external_code(output)
    print(f"{number} external functions written to {output} ({output.stat().st_size / 1e6:.1f} MB). Keep this file private.")


if __name__ == "__main__":
    main()
