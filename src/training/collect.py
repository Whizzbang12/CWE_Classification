"""Collect the scores of all finished runs into one table.

  python src/training/collect.py --runs <folder with run folders> --output scores.csv
Only runs with a valid done.json are included.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from training import paths, runs


def collect(folder):
    rows = []
    for done_path in sorted(Path(folder).glob("*/done.json")):
        run_id = done_path.parent.name
        done = runs.completed(folder, run_id)
        results = paths.read_json(done_path.parent / "metrics.json")
        if done is None or results is None:
            continue
        config = done["config"]
        for checkpoint in ["full_validation_checkpoint", "budget_validation_checkpoint"]:
            for evaluation, score in results.get(checkpoint, {}).items():
                levels = {"fine": score, **score.get("parent", {})}
                for level, values in levels.items():
                    rows.append({"run_id": run_id, "protocol": config.get("protocol"), "encoder": config.get("encoder"), "method": config.get("method"), "label_fraction": config.get("label_fraction"), "seed": config.get("seed"), "checkpoint": checkpoint.replace("_checkpoint", ""), "evaluation_set": evaluation, "level": level, **{k: v for k, v in values.items() if k != "parent"}, "fingerprint": done["fingerprint"]})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    table = collect(args.runs or paths.output_dir())
    table.to_csv(args.output, index=False)
    print(f"{table.run_id.nunique() if len(table) else 0} finished runs, {len(table)} rows -> {args.output}")


if __name__ == "__main__":
    main()
