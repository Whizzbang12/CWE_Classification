"""Get the source code of functions by their identifiers, and check that it is the expected code."""

from pathlib import Path

import pandas as pd

from . import paths

DIVERSEVUL_REPO = "claudios/DiverseVul"
DIVERSEVUL_REVISION = "98c294b3caaa94170e77282f1587ea20c3d59784"


def diversevul_frame():
    """All rows of the pinned revision in a fixed order. Row i has the identifier dv-i."""
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(DIVERSEVUL_REPO, repo_type="dataset", revision=DIVERSEVUL_REVISION))
    files = sorted(folder.glob("data/*.parquet"), key=lambda p: p.name)
    return pd.concat((pd.read_parquet(path, columns=["func"]) for path in files), ignore_index=True)


def codes_for(table):
    """Dictionary code_id -> code for a table with columns row_id, code_id and source.

    DiverseVul code comes from Hugging Face. BigVul and MegaVul code comes from the external code file.
    """
    table = table.drop_duplicates("code_id")
    result = {}
    dv = table[table.source == "diversevul"]
    if len(dv):
        functions = diversevul_frame().func
        for row_id, code_id in zip(dv.row_id, dv.code_id):
            code = str(functions.iat[int(row_id.split("-")[1])])
            if paths.short_hash(code) != code_id:
                raise ValueError(f"{row_id}: the downloaded code does not match the manifest")
            result[code_id] = code
    other = table[table.source != "diversevul"]
    if len(other):
        path = paths.external_code_file()
        if not path.exists():
            raise FileNotFoundError(f"External code file not found: {path}. Build it with src/data_preparation/build_package.py.")
        stored = pd.read_parquet(path)
        lookup = dict(zip(stored.code_id, stored.func))
        for code_id in other.code_id:
            if code_id not in lookup or paths.short_hash(lookup[code_id]) != code_id:
                raise ValueError(f"{code_id}: missing or wrong in the external code file")
            result[code_id] = lookup[code_id]
    return result
