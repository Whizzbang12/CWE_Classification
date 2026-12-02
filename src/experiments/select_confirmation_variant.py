"""Choose the improved SSL method for the second split, from validation scores only.

  python src/experiments/select_confirmation_variant.py --runs <folder with run folders>

The rule is configs/experiments/confirmation_selection_rule.json. It was written before any result existed.
The result goes to configs/experiments/confirmation_selection.json (or --output) and is not overwritten.
scheduler.resolve_tiers needs that file before it accepts the tier 'confirmation_improved'.
"""

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from training import paths, runs


def validation_scores(folder, run_id):
    """Only the two validation numbers are taken from the result file. Nothing else is looked at."""
    done = runs.completed(folder, run_id)
    if done is None:
        raise SystemExit(f"Not finished: {run_id}. All candidate runs are needed.")
    entry = paths.read_json(Path(folder) / run_id / "metrics.json")["full_validation_checkpoint"]["val"]
    return entry["macro_f1"], entry["rare_f1"], done


def choose(rule, means):
    """`means` maps candidate -> (mean validation macro-F1, mean validation rare F1)."""
    order = list(rule["candidates"])
    best = max(value[0] for value in means.values())
    close = [name for name in order if means[name][0] >= best - rule["tie_margin"]]
    # max keeps the first of equal values, and `close` is in the fixed order.
    return max(close, key=lambda name: means[name][1] or 0.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs")
    parser.add_argument("--output", default=str(paths.CONFIGS / "confirmation_selection.json"))
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise SystemExit(f"A choice already exists and is not changed: {args.output}")
    folder = Path(args.runs) if args.runs else paths.output_dir()
    rule = paths.read_json(paths.CONFIGS / "confirmation_selection_rule.json")
    means, used, protocol_fingerprints = {}, {}, set()
    for candidate in rule["candidates"]:
        values = []
        for fraction in rule["label_fractions"]:
            for seed in rule["seeds"]:
                run_id = f"{rule['protocol']}-{rule['encoder']}-{candidate}-f{int(round(fraction * 100)):02d}-s{seed}"
                macro, rare, done = validation_scores(folder, run_id)
                values.append((macro, rare or 0.0))
                used[run_id] = done["fingerprint"]
                protocol_fingerprints.add(done["protocol_fingerprint"])
        means[candidate] = (sum(v[0] for v in values) / len(values), sum(v[1] for v in values) / len(values))
    if len(protocol_fingerprints) != 1:
        raise SystemExit("The candidate runs were trained on different data")
    variant = choose(rule, means)
    paths.write_json(args.output, {"variant": variant, "chosen": time.strftime("%Y-%m-%d %H:%M:%S"), "rule_fingerprint": paths.fingerprint(rule), "mean_validation_macro_f1_and_rare_f1": means, "runs_used": used})
    for name, (macro, rare) in means.items():
        print(f"{name}: validation macro-F1 {macro:.4f}, rare {rare:.4f}")
    print(f"chosen: {variant} -> {args.output}")


if __name__ == "__main__":
    main()
