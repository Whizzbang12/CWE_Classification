"""Check that the saved predicted classes give exactly the reported scores.

  python src/training/verify.py --runs <folder with run folders>

For analysis (paired bootstrap, confusion matrices, error examples) use load_predictions below. It reads the saved
predicted classes. Do not take the argmax of the saved probabilities again: they are stored with less precision.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from training import metrics, paths, protocols, runs

CHECKPOINTS = {"full_validation_checkpoint": "", "budget_validation_checkpoint": "budget_"}


def read_saved(folder, name):
    """row_ids and predicted CWE names of one saved prediction file."""
    with np.load(Path(folder) / f"predictions_{name}.npz", allow_pickle=False) as data:
        classes = data["classes"].astype(str)
        return data["row_ids"].astype(str), classes[data["predicted_ids"]], data["predicted_ids"]


def load_predictions(run_folder, protocol, name, prefix=""):
    """The protocol rows of one prediction set ('val', 'test' or 'external') with a column 'predicted', in saved order."""
    row_ids, predicted, predicted_ids = read_saved(run_folder, f"{prefix}{name}")
    table = protocol.functions.set_index("row_id", drop=False)
    roles = {"val": ["val"], "test": ["test", "extra_test"], "external": ["external"]}[name]
    rows = table[table.role.isin(roles)].loc[row_ids].reset_index(drop=True)
    return rows.assign(predicted=predicted, predicted_id=predicted_ids)


def recompute(run_folder, config, protocol):
    """All scores again, from the saved predicted classes only."""
    run_folder = Path(run_folder)
    mapping = metrics.parent_mapping()
    out = {}
    if config["method"] == "llm":
        predicted = pd.read_csv(run_folder / "predicted.csv", keep_default_na=False)
        rows = protocol.functions.set_index("row_id", drop=False)
        rows = rows[rows.role.isin(["test", "extra_test"])].loc[predicted.row_id].reset_index(drop=True)
        return {"full_validation_checkpoint": metrics.evaluate_sets(protocol, rows, predicted.predicted, mapping)}
    for checkpoint, prefix in CHECKPOINTS.items():
        found = {}
        for name in ["val", "test", "external"]:
            if (run_folder / f"predictions_{prefix}{name}.npz").exists():
                found[name] = load_predictions(run_folder, protocol, name, prefix)
        if found:
            out[checkpoint] = metrics.score_sets(protocol, found, mapping)
    return out


def verify_run(run_folder, protocol=None):
    """List of differences between metrics.json and the scores computed again. An empty list means exact equality."""
    run_folder = Path(run_folder)
    done = paths.read_json(run_folder / "done.json")
    config = done["config"]
    protocol = protocol or protocols.Protocol(config["protocol"])
    if protocol.meta["fingerprint"] != done["protocol_fingerprint"]:
        return ["the protocol differs from the one of this run"]
    reported = paths.read_json(run_folder / "metrics.json")
    again = recompute(run_folder, config, protocol)
    return [f"{checkpoint}/{name}" for checkpoint in again for name in set(again[checkpoint]) | set(reported.get(checkpoint, {})) if reported.get(checkpoint, {}).get(name) != again[checkpoint].get(name)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs")
    args = parser.parse_args(argv)
    folder = Path(args.runs or paths.output_dir())
    loaded, checked, bad = {}, 0, 0
    for done_path in sorted(folder.glob("*/done.json")):
        if runs.completed(folder, done_path.parent.name) is None:
            continue
        name = paths.read_json(done_path)["config"]["protocol"]
        loaded.setdefault(name, protocols.Protocol(name))
        differences = verify_run(done_path.parent, loaded[name])
        checked += 1
        if differences:
            bad += 1
            print(f"{done_path.parent.name}: DIFFERENT {differences}")
    print(f"{checked - bad} of {checked} runs reproduce their scores exactly")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
