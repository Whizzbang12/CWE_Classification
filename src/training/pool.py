"""The pool of non-vulnerable functions for the unlabeled data (adviser item B4)."""

import numpy as np
import pandas as pd

from . import paths


def load_pool(protocol_name, folder=None):
    base = (folder or paths.POOL) / protocol_name
    meta = paths.read_json(base / "meta.json")
    if meta is None:
        raise FileNotFoundError(f"No non-vulnerable pool for protocol '{protocol_name}' in {base.parent}")
    table = pd.read_csv(base / "pool.csv.gz", keep_default_na=False)
    found = paths.short_hash("\n".join(table.row_id + "|" + table.code_id))
    if found != meta["fingerprint"]:
        raise ValueError("The pool file was changed")
    return table, meta


def sample(pool, seed, count):
    """`count` pool functions for one seed. A larger count contains the smaller one, and the same seed gives the same functions."""
    key = np.array([paths.short_hash(f"{seed}:{row_id}") for row_id in pool.row_id])
    chosen = np.argsort(key, kind="stable")[:min(count, len(pool))]
    out = pool.iloc[chosen][["row_id", "code_id"]].reset_index(drop=True)
    return out.assign(source="diversevul")


def mixture_count(number_of_vulnerable_unlabeled, ratio, pool_size):
    """How many non-vulnerable functions join the vulnerable unlabeled functions: `ratio` of them for each one."""
    return min(int(round(ratio * number_of_vulnerable_unlabeled)), pool_size)
