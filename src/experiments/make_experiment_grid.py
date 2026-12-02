"""Write the experiment grid: every run of the study with its settings and dependencies.

  python src/experiments/make_experiment_grid.py --check          # compare the code with the frozen file; changes nothing
  python src/experiments/make_experiment_grid.py --output <file>  # write a new copy somewhere else

The frozen grid is configs/experiments/experiment_grid.json. It must not change after results exist, so the program
refuses to overwrite it (use --force only if you know why). The grid holds more runs than were executed:
the three confirm_* tiers are conditional (only the method chosen by select_confirmation_variant.py is run)
and the tier 'optional' was not run. The choice of runs does not use any test score.
Time, storage and cost estimates of the original program are not part of this repository.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from training import paths, protocols, selection

NONVULNERABLE_RATIO = 15
LLM = {"name": "Qwen/Qwen2.5-Coder-7B-Instruct", "revision": "c03e6d358207e414f1eca0bb1891e29f1db0e242", "batch_size": 8, "minimum_gpu_gib": 22}
FRACTIONS, SEEDS = protocols.LABEL_FRACTIONS, protocols.SEEDS

grid = []


def run_id(protocol_name, encoder, arm, fraction, seed):
    size = "full" if fraction == 1 else f"f{int(round(fraction * 100)):02d}"
    return f"{protocol_name}-{encoder}-{arm}-{size}-s{seed}"


def add(arm, tier, adviser, protocol_name, fraction, seed, config, teacher_arm=None, encoder="codebert", priority=100, note=""):
    identifier = run_id(protocol_name, encoder, arm, fraction, seed)
    full = {"protocol": protocol_name, "label_fraction": fraction, "seed": seed, "encoder": encoder, **config}
    teacher = run_id(protocol_name, encoder, teacher_arm, fraction, seed) if teacher_arm else None
    if teacher:
        full["teacher"] = teacher
    grid.append({"run_id": identifier, "arm": arm, "tier": tier, "priority": priority, "adviser_items": adviser, "depends_on": [teacher] if teacher else [], "note": note, "config": full})


def three_arms(protocol_name, tier, adviser, seeds=SEEDS, encoder="codebert", extra=None, priority=100):
    """Standard supervised (teacher), step-matched supervised and one-round SSL, with matched settings."""
    extra = extra or {}
    for fraction in FRACTIONS:
        for seed in seeds:
            add("sup", tier, adviser, protocol_name, fraction, seed, {"method": "supervised", "predict": ["val", "test", "external", "unlabeled"], **extra.get("sup", {})}, encoder=encoder, priority=priority)
            add("long", tier, adviser, protocol_name, fraction, seed, {"method": "long_supervised", "evaluations": 10, "predict": ["val", "test", "external", "unlabeled"], **extra.get("long", {})}, encoder=encoder, priority=priority)
            add("ssl", tier, adviser, protocol_name, fraction, seed, {"method": "ssl", "evaluations": 10, **extra.get("ssl", {})}, teacher_arm="sup", encoder=encoder, priority=priority)


# ---- core: the main study on the controlled protocol (B1-B4, C3 without extra runs)
free_budget = {"validation_budget_checkpoint": True}
three_arms("controlled", "core", "B1;B3 (long teacher);C3;E1;E3", extra={
    "sup": {**free_budget, "predict_nonvulnerable_ratio": NONVULNERABLE_RATIO, "keep_model": True},
    "long": {**free_budget, "keep_model": True},
    "ssl": free_budget,
}, priority=10)
for fraction in FRACTIONS:
    for seed in SEEDS:
        add("sslclass", "core", "B2", "controlled", fraction, seed, {"method": "ssl", "evaluations": 10, "selector": {"name": "class_quota", "fraction": selection.PSEUDO_FRACTION, "alpha": 1 / 3}}, teacher_arm="sup", priority=20)
        add("ssllong", "core", "B3", "controlled", fraction, seed, {"method": "ssl", "evaluations": 10}, teacher_arm="long", priority=20)
        add("sslpool", "core", "B4", "controlled", fraction, seed, {"method": "ssl", "evaluations": 10, "nonvulnerable_ratio": NONVULNERABLE_RATIO}, teacher_arm="sup", priority=20)
add("fullsup", "core", "context (B1)", "controlled", 1, 0, {"method": "full_supervised", "class_weight_source": "train_set"}, priority=30)

# ---- additional baselines
three_arms("controlled", "baselines", "D2", encoder="unixcoder", priority=10)
add("fullsup", "baselines", "D2 (context)", "controlled", 1, 0, {"method": "full_supervised", "class_weight_source": "train_set"}, encoder="unixcoder", priority=10)
moevd = {"method": "supervised", "loss": "focal", "focal_gamma": 1.0, "learning_rate": 1e-5, "batch_size": 32, "preprocessing": "clean_lines"}
for fraction in FRACTIONS:
    for seed in SEEDS:
        add("moevdrouter", "baselines", "D1", "controlled", fraction, seed, moevd, priority=20)
add("moevdrouter", "baselines", "D1 (context)", "controlled", 1, 0, {**moevd, "method": "full_supervised", "class_weight_source": "train_set"}, priority=20)
add("llmzero", "baselines", "D3", "controlled", 1, 0, {"method": "llm", "llm": LLM, "shots": 0, "predict": ["test"]}, encoder="llm", priority=30)
add("llmfew", "baselines", "D3", "controlled", 0.05, 0, {"method": "llm", "llm": LLM, "shots": 5, "predict": ["test"]}, encoder="llm", priority=30)

# ---- confirmation on the second split
three_arms("confirmation", "confirmation", "C2", priority=10)
add("fullsup", "confirmation", "C2 (context)", "confirmation", 1, 0, {"method": "full_supervised", "class_weight_source": "train_set"}, priority=20)

# ---- confirmation of ONE improved method, chosen later from validation scores only. All three options are defined now.
IMPROVED = "C2 (improved SSL, chosen by validation rule)"
quota = {"name": "class_quota", "fraction": selection.PSEUDO_FRACTION, "alpha": 1 / 3}
for fraction in FRACTIONS:
    for seed in SEEDS:
        add("sslclass", "confirm_sslclass", IMPROVED, "confirmation", fraction, seed, {"method": "ssl", "evaluations": 10, "selector": quota}, teacher_arm="sup", priority=10)
        add("ssllong", "confirm_ssllong", IMPROVED, "confirmation", fraction, seed, {"method": "ssl", "evaluations": 10}, teacher_arm="long", priority=10)
        # The same training as the confirmation 'sup' run; in addition it predicts the pool of the second split.
        add("suppool", "confirm_sslpool", IMPROVED + ": teacher with pool predictions", "confirmation", fraction, seed, {"method": "supervised", "predict": ["val", "test", "external", "unlabeled"], "predict_nonvulnerable_ratio": NONVULNERABLE_RATIO}, priority=10)
        add("sslpool", "confirm_sslpool", IMPROVED, "confirmation", fraction, seed, {"method": "ssl", "evaluations": 10, "nonvulnerable_ratio": NONVULNERABLE_RATIO}, teacher_arm="suppool", priority=10)

# ---- alternative labeling rule (all budgets and seeds)
three_arms("single_label", "labels", "E5", priority=10)

# ---- optional ablations
for fraction in FRACTIONS:
    for seed in SEEDS:
        add("sslreweight", "optional", "B1 (ablation: class weights from labeled plus pseudo labels)", "controlled", fraction, seed, {"method": "ssl", "evaluations": 10, "class_weight_source": "train_set"}, teacher_arm="sup", priority=20)
        add("sslbudgetteacher", "optional", "C3 (SSL teacher chosen with the small validation set)", "controlled", fraction, seed, {"method": "ssl", "evaluations": 10, "teacher_checkpoint": "budget", "validation_budget_checkpoint": True}, teacher_arm="sup", priority=30)

ids = [r["run_id"] for r in grid]
assert len(ids) == len(set(ids)), "run ids are not unique"
assert all(d in set(ids) for r in grid for d in r["depends_on"])


FROZEN = paths.CONFIGS / "experiment_grid.json"


def document():
    """The content of the grid file, exactly as the original program wrote it."""
    return {"status": "PROPOSED - needs approval before execution", "nonvulnerable_ratio": NONVULNERABLE_RATIO, "defaults": {}, "runs": grid}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(FROZEN))
    parser.add_argument("--check", action="store_true", help="compare with the frozen grid file and exit 1 if they differ")
    parser.add_argument("--force", action="store_true", help="allow overwriting an existing output file")
    args = parser.parse_args(argv)
    new = json.loads(json.dumps(document()))
    if args.check:
        frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
        kept = {r["run_id"]: r["config"].get("keep_model") for r in frozen["runs"]}
        # keep_model only says whether the trained model is kept. It is not part of the run fingerprint (training/runs.py).
        # The frozen file has it set for 4 more runs than this code (the four 25% seed-0 SSL variants, kept for local checks).
        extra = sorted(r["run_id"] for r in new["runs"] if kept.get(r["run_id"]) != r["config"].get("keep_model"))
        for document_ in (new, frozen):
            for r in document_["runs"]:
                r["config"].pop("keep_model", None)
        same = frozen == new
        print(f"{len(grid)} runs in the code, {len(frozen['runs'])} in {FROZEN.name}: {'identical except keep_model' if same else 'DIFFERENT'}; keep_model differs for {extra}")
        sys.exit(0 if same else 1)
    target = Path(args.output)
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists. The frozen grid is not overwritten (use --check, another --output, or --force).")
    paths.write_json(target, document())
    print(f"{len(grid)} runs written to {target}")


if __name__ == "__main__":
    main()
