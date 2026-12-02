"""Shared reading of the finished runs of the controlled experiments."""

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from training import metrics, paths, protocols, runs, verify

ROOT = paths.ROOT
OUTPUT = ROOT / "results" / "controlled_experiments"
RUNS = Path(os.environ.get("PROJECT_RESULT_RUNS", paths.output_dir()))
RUN_ID = re.compile(r"^(?P<protocol>[a-z_]+)-(?P<encoder>[a-z]+)-(?P<method>[a-z]+)-(?:f(?P<percent>\d+)|full)-s(?P<seed>\d+)$")


@lru_cache(maxsize=None)
def protocol(name):
    return protocols.Protocol(name)


@lru_cache(maxsize=1)
def projects():
    """row_id -> project name for DiverseVul, BigVul and MegaVul functions."""
    index = pd.read_csv(ROOT / "results" / "data_quality" / "vulnerable_function_index.csv", usecols=["row_id", "project"], keep_default_na=False)
    return index.set_index("row_id").project


@lru_cache(maxsize=1)
def run_table():
    """One row per finished run, with the parts of its identifier."""
    rows = []
    for folder in sorted(p for p in RUNS.iterdir() if (p / "done.json").exists()):
        if runs.completed(RUNS, folder.name) is None:
            raise ValueError(f"{folder.name}: files do not match done.json")
        found = RUN_ID.match(folder.name)
        if not found:
            raise ValueError(f"Unexpected run name {folder.name}")
        parts = found.groupdict()
        percent = parts.pop("percent")
        rows.append({"run_id": folder.name, **parts, "fraction": int(percent) if percent else 100, "seed": int(parts["seed"]), "folder": folder})
    return pd.DataFrame(rows)


@lru_cache(maxsize=None)
def predictions(run_id, name, prefix=""):
    """Protocol rows of one prediction set with the column 'predicted' and the column 'project'. None if not saved."""
    folder = RUNS / run_id
    data = protocol(RUN_ID.match(run_id)["protocol"])
    llm = folder / "predicted.csv"
    if llm.exists():
        if name != "test" or prefix:
            return None
        saved = pd.read_csv(llm, keep_default_na=False)
        rows = data.functions.set_index("row_id", drop=False).loc[saved.row_id].reset_index(drop=True)
        rows = rows.assign(predicted=saved.predicted.to_numpy())
    else:
        if not (folder / f"predictions_{prefix}{name}.npz").exists():
            return None
        rows = verify.load_predictions(folder, data, name, prefix)
    return rows.assign(project=projects().reindex(rows.row_id).to_numpy())


def part_name(name):
    """The prediction file that holds an evaluation set: 'bigvul:eval_strict' is in the external file."""
    return "external" if ":" in name else "test"


def evaluation_rows(run_id, evaluation="eval_test", level="fine", prefix=""):
    """Rows of one evaluation set with columns 'truth', 'guess' and 'project'.

    evaluation: an eval_ column of the protocol, or 'bigvul:eval_...' / 'megavul:eval_...'.
    level: 'fine', 'pillar' or 'view_1003'.
    """
    rows = predictions(run_id, part_name(evaluation), prefix)
    if rows is None:
        return None
    column = evaluation
    if ":" in evaluation:
        source, column = evaluation.split(":")
        rows = rows[rows.source == source]
    rows = rows[rows[column].astype(str) == "True"]
    truth = rows.label_historical if column == "eval_historical_test" else rows.label
    guess = rows.predicted
    if level != "fine":
        table = parent_mapping()[level]
        truth = truth.map(lambda c: table.get(c, ""))
        guess = guess.map(lambda c: table.get(c, "") or "unmapped")
    out = pd.DataFrame({"row_id": rows.row_id.to_numpy(), "truth": truth.to_numpy(), "guess": guess.to_numpy(), "project": rows.project.to_numpy()})
    return out[out.truth != ""].reset_index(drop=True)


@lru_cache(maxsize=1)
def parent_mapping():
    return metrics.parent_mapping()
