"""Scientific tests of the experiment pipeline: data protocols, equivalence with the original notebook,
losses, metrics and pseudo-label selection, the experiment grid and step matching, the conditional confirmation choice,
checkpoint selection and resume, and small training smoke tests. They use the manifests in data/manifests and small test data.
Nothing is rented and no cloud machine is used.

  python tests/test_experiment_pipeline.py --suite portable     tests that need no GPU, no training and no private data (CPU, a few minutes)
  python tests/test_experiment_pipeline.py                      all tests; the training smoke tests train small models (GPU or patience) and need
                                                                the data cache of src/data_quality, the model files and the private external code file
  python -m pytest tests -q                                     the portable suite

Options: --results <csv file>, --work <folder for temporary files>, --only <comma list of areas>.
Temporary files and the result table go to the work folder (a new temporary folder by default), never into the repository.
"""

import argparse
import ast
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
EXP = SRC / "experiments"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

import scheduler
from training import checkpoints, paths, pool as pools, protocols, runs, selection

ROOT = paths.ROOT
WORK = Path(tempfile.gettempdir()) / "cwe-tests"
ROWS = []
AREAS = {}


def record(area, name, status, detail=""):
    ROWS.append({"area": area, "test": name, "result": status, "detail": str(detail)})
    print(f"[{status}] {area} | {name} | {detail}", flush=True)


def check(area, name, condition, detail=""):
    record(area, name, "PASS" if condition else "FAIL", detail)


def area(function):
    AREAS[function.__name__] = function
    return function


def python(*arguments, env=None, cwd=None):
    return subprocess.run([sys.executable, *map(str, arguments)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PROJECT_LOCAL_DIR": os.environ.get("PROJECT_LOCAL_DIR", str(WORK / "local")), **(env or {})}, cwd=cwd or ROOT)


# ---------------------------------------------------------------- code, layout and settings
@area
def syntax():
    files = [p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts]
    errors = []
    for path in files:
        try:
            py_compile.compile(str(path), cfile=str(WORK / "compiled.pyc"), doraise=True)
        except py_compile.PyCompileError as error:
            errors.append(f"{path.name}: {error.msg}")
    check("code", "Python files compile", not errors, f"{len(files)} files {errors[:2]}")
    modules = ["training." + p.stem for p in (SRC / "training").glob("*.py") if p.stem != "__init__"]
    modules += ["scheduler", "make_experiment_grid", "select_confirmation_variant", "prepare_data", "build_package"]
    code = f"import sys; sys.path[:0] = [r'{SRC}', r'{EXP}', r'{SRC / 'data_preparation'}']; import importlib; [importlib.import_module(m) for m in {modules!r}]"
    result = python("-c", code)
    check("code", "retained modules can be imported (training, experiments, data preparation)", result.returncode == 0, result.stderr[-300:] if result.returncode else f"{len(modules)} modules")
    check("code", "checkpoints.py is a standalone module of src/training and engine.py imports it", (SRC / "training" / "checkpoints.py").is_file() and "import checkpoints" in (SRC / "training" / "engine.py").read_text(encoding="utf-8"))


@area
def repository_layout():
    names = ["analysis_plan.json", "confirmation_selection.json", "confirmation_selection_rule.json", "experiment_grid.json"]
    check("layout", "experiment configurations are in configs/experiments", all((paths.CONFIGS / n).is_file() for n in names), str(paths.CONFIGS.relative_to(ROOT)))
    folders = ["controlled", "confirmation", "historical", "single_label"]
    check("layout", "protocol manifests are in data/manifests/protocols", all((paths.PROTOCOLS / f / n).is_file() for f in folders for n in ["functions.csv.gz", "label_budgets.csv.gz", "validation_budgets.csv.gz", "meta.json"]))
    check("layout", "pool manifests are in data/manifests/nonvulnerable_pool", all((paths.POOL / f / n).is_file() for f in ["controlled", "confirmation"] for n in ["pool.csv.gz", "meta.json"]))
    check("layout", "nine notebooks are in src/notebooks/", len(list((SRC / "notebooks").rglob("*.ipynb"))) == 9)
    check("layout", "one README.md at the root and none below", [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("README.md") if ".git" not in p.parts and "local" not in p.relative_to(ROOT).parts[:1]] == ["README.md"])


@area
def grid_matches_frozen():
    """The grid code writes the same runs as the frozen configs/experiments/experiment_grid.json (only the keep_model flag differs for 4 runs)."""
    import make_experiment_grid as builder

    frozen = json.loads((paths.CONFIGS / "experiment_grid.json").read_text(encoding="utf-8"))
    new = json.loads(json.dumps(builder.document()))
    different = sorted(r["run_id"] for r, f in zip(new["runs"], frozen["runs"]) if r["config"].get("keep_model") != f["config"].get("keep_model"))
    for document in (new, frozen):
        for r in document["runs"]:
            r["config"].pop("keep_model", None)
    check("configuration", "grid code and frozen grid file hold the same 336 runs and settings (except keep_model)", new == frozen and len(frozen["runs"]) == 336, f"keep_model differs for {len(different)} runs: {different}")
    check("configuration", "the frozen grid has the executed tiers core 91, baselines 64, confirmation 46, labels 45 and the conditional confirm_* tiers 15/15/30 and optional 30",
          {t: sum(r["tier"] == t for r in frozen["runs"]) for t in ["core", "baselines", "confirmation", "labels", "confirm_sslclass", "confirm_ssllong", "confirm_sslpool", "optional"]} == {"core": 91, "baselines": 64, "confirmation": 46, "labels": 45, "confirm_sslclass": 15, "confirm_ssllong": 15, "confirm_sslpool": 30, "optional": 30})


@area
def configurations():
    grid = paths.read_json(paths.CONFIGS / "experiment_grid.json")
    ids = {r["run_id"] for r in grid["runs"]}
    configs = {r["run_id"]: runs.full_config({**r["config"], "run_id": r["run_id"]}) for r in grid["runs"]}
    check("configuration", "every run of the grid is a valid configuration", len(configs) == len(grid["runs"]), f"{len(configs)} runs")
    check("configuration", "run ids are unique and every dependency exists", len(ids) == len(grid["runs"]) and all(d in ids for r in grid["runs"] for d in r["depends_on"]))
    same = all(configs[r["config"]["teacher"]][k] == configs[r["run_id"]][k] for r in grid["runs"] if r["config"].get("teacher") for k in ["protocol", "seed", "label_fraction", "encoder"])
    check("configuration", "each teacher has the same protocol, seed, budget and encoder as its SSL run", same)
    teachers = [r for r in grid["runs"] if r["config"].get("teacher")]
    check("configuration", "each teacher saves the unlabeled predictions (and the pool where needed)", all("unlabeled" in configs[r["config"]["teacher"]]["predict"] and configs[r["config"]["teacher"]]["predict_nonvulnerable_ratio"] >= configs[r["run_id"]]["nonvulnerable_ratio"] for r in teachers), f"{len(teachers)} SSL runs")
    core = [c for i, c in configs.items() if i.startswith("controlled-codebert-") and c["label_fraction"] < 1]
    check("configuration", "core runs cover 3 budgets x 5 seeds for every arm", all(len({(c["label_fraction"], c["seed"]) for i, c in configs.items() if i.startswith(f"controlled-codebert-{arm}-f")}) == 15 for arm in ["sup", "long", "ssl", "sslclass", "ssllong", "sslpool"]), f"{len(core)} runs")
    # Controlled comparison: the arms must agree in everything but the data and the number of epochs.
    a, b = configs["controlled-codebert-long-f05-s0"], configs["controlled-codebert-ssl-f05-s0"]
    p = protocols.Protocol("controlled")
    labeled, unlabeled = p.split(0.05, 0)
    plan_a, plan_b = runs.sizes(a, len(labeled), len(unlabeled)), runs.sizes(b, len(labeled), len(unlabeled))
    differing = sorted(k for k in a if a[k] != b[k])
    check("configuration", "long and SSL arms share class weights, precision, batch and learning rate", all(a[k] == b[k] for k in ["class_weight_source", "precision", "batch_size", "learning_rate", "warmup", "max_length", "loss"]), f"differ only in {differing}")
    check("configuration", "long and SSL arms have 10 checkpoints and almost equal steps", plan_a["evaluations"] == plan_b["evaluations"] == 10 and abs(plan_a["steps"] - plan_b["steps"]) / plan_b["steps"] < 0.03, f"steps {plan_a['steps']} and {plan_b['steps']}")


@area
def data_protocols():
    names = ["historical", "controlled", "confirmation", "single_label"]
    for name in names:
        p = protocols.Protocol(name)
        ok = True
        for fraction in protocols.LABEL_FRACTIONS:
            for seed in protocols.SEEDS:
                labeled, unlabeled = p.split(fraction, seed)
                ok &= len(labeled) + len(unlabeled) == len(p.role("train")) and "label" not in unlabeled.columns and set(labeled.label) == set(p.classes)
        check("data", f"{name}: 15 label sets rebuild from the manifest; unlabeled rows carry no label", ok, f"{len(p.role('train'))} training rows, {len(p.classes)} classes")
        check("data", f"{name}: classes, rare classes and counts agree with the training rows", p.role("train").label.value_counts().to_dict() == p.meta["train_counts"] and p.rare == {c for c, n in p.meta["train_counts"].items() if n < 50})
        check("data", f"{name}: validation budget mask has the size of the labeled share", all(abs(p.validation_budget_mask(f, 0).mean() - f) < 0.07 for f in protocols.LABEL_FRACTIONS))
    changed = WORK / "tampered"
    shutil.rmtree(changed, ignore_errors=True)
    shutil.copytree(paths.PROTOCOLS / "controlled", changed / "controlled")
    table = pd.read_csv(changed / "controlled" / "functions.csv.gz", keep_default_na=False)
    table.loc[0, "label"] = "CWE-000"
    table.to_csv(changed / "controlled" / "functions.csv.gz", index=False)
    try:
        protocols.Protocol("controlled", changed)
        check("data", "a changed manifest is refused", False)
    except ValueError as error:
        check("data", "a changed manifest is refused", True, error)

    other, other_meta = pools.load_pool("confirmation")
    confirmation = protocols.Protocol("confirmation")
    held = pd.concat([confirmation.role("val"), confirmation.role("test"), confirmation.role("external")])
    check("data", "confirmation pool: no row or code of its validation, test or external functions; large enough", not set(other.code_id) & set(held.code_id) and other_meta["protocol_fingerprint"] == confirmation.meta["fingerprint"] and len(other) >= 15 * max(len(confirmation.split(f, s)[1]) for f in protocols.LABEL_FRACTIONS for s in protocols.SEEDS), f"{len(other)} functions")
    pool, meta = pools.load_pool("controlled")
    p = protocols.Protocol("controlled")
    held_out = pd.concat([p.role("val"), p.role("test"), p.role("external")])
    check("data", "pool shares no row or code with validation, test or external functions", not set(pool.row_id) & set(held_out.row_id) and not set(pool.code_id) & set(held_out.code_id), f"{len(pool)} functions")
    check("data", "pool has no label column", not {"label", "cwe_label", "cwes", "cwe"} & set(pool.columns), list(pool.columns))
    small, large = pools.sample(pool, 3, 500), pools.sample(pool, 3, 2000)
    check("data", "pool samples are repeatable, nested and differ between seeds", small.equals(pools.sample(pool, 3, 500)) and list(large.row_id[:500]) == list(small.row_id) and set(small.row_id) != set(pools.sample(pool, 4, 500).row_id))
    check("data", "pool metadata belongs to the current controlled protocol", meta["protocol_fingerprint"] == p.meta["fingerprint"])
    ratio = paths.read_json(paths.CONFIGS / "experiment_grid.json")["nonvulnerable_ratio"]
    largest = max(len(p.split(f, s)[1]) for f in protocols.LABEL_FRACTIONS for s in protocols.SEEDS)
    check("data", "pool is large enough for the chosen mixture in every budget", len(pool) >= ratio * largest, f"{ratio} x {largest} <= {len(pool)}")


@area
def equivalence_with_original():
    """The new code against analysis.ipynb and the saved results of the original runs."""
    p = protocols.Protocol("historical")
    train = p.role("train").rename(columns={"label": "cwe_label"})
    cells = json.loads((SRC / "notebooks" / "original" / "analysis.ipynb").read_text(encoding="utf-8"))["cells"]
    source = "".join(cells[13]["source"])
    namespace = {"train_df": train, "train_counts": train.cwe_label.value_counts()}
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "make_label_split")
    exec(compile(ast.Module(body=[node], type_ignores=[]), "cell13", "exec"), namespace)
    same = all(
        list(p.split(f, s)[0].row_id) == list(namespace["make_label_split"](f, s)[0].row_id)
        and list(p.split(f, s)[1].row_id) == list(namespace["make_label_split"](f, s)[1].row_id)
        for f in protocols.LABEL_FRACTIONS for s in protocols.SEEDS
    )
    check("equivalence", "same labeled and unlabeled rows, in the same order, as make_label_split of the notebook", same, "15 label sets")
    if not (ROOT / "results" / "baseline").exists():
        record("equivalence", "pseudo-label selection reproduces the saved SSL runs", "SKIPPED", "no old results")
        return
    rare_ids = [p.label2id[c] for c in p.rare]
    differences = []
    for fraction in protocols.LABEL_FRACTIONS:
        for seed in protocols.SEEDS:
            name = f"frac{fraction}_seed{seed}"
            probabilities = np.load(ROOT / "results" / "baseline" / f"{name}_unlabeled_proba.npy")
            labeled, unlabeled = p.split(fraction, seed)
            chosen = selection.global_top(probabilities, selection.target_count(len(unlabeled)))
            truth = p.hidden_labels(unlabeled.row_id.iloc[chosen]).map(p.label2id).to_numpy()
            new = selection.pseudo_label_statistics(probabilities[chosen].argmax(axis=1), truth, rare_ids)
            old = pd.read_csv(ROOT / "results" / "ssl" / f"{name}_pseudo.csv").iloc[0]
            if new["pseudo_rows"] != old.pseudo_rows or new["pseudo_rows_rare"] != old.pseudo_rows_rare or abs(new["pseudo_precision"] - old.pseudo_precision) > 1e-9:
                differences.append((name, new["pseudo_rows"], int(old.pseudo_rows), round(new["pseudo_precision"], 4), round(old.pseudo_precision, 4)))
    check("equivalence", "pseudo-label selection reproduces the saved statistics of the 15 SSL runs", not differences, differences[:3] or "rows, rare rows and precision equal")


@area
def selection_losses_metrics():
    import torch

    from training import losses, metrics

    rng = np.random.RandomState(0)
    probabilities = rng.dirichlet(np.ones(6) * 0.3, size=500)
    k = 100
    expected = pd.Series(probabilities.max(axis=1)).nlargest(k).index.to_numpy()
    check("methods", "global top selection equals pandas nlargest", np.array_equal(selection.global_top(probabilities, k), expected))
    counts = np.array([400, 200, 100, 40, 10, 5])
    chosen = selection.class_quota(probabilities, k, labeled_counts=counts)
    predicted = probabilities.argmax(axis=1)
    rare_before = np.isin(predicted[expected], [3, 4, 5]).sum() / k
    rare_after = np.isin(predicted[chosen], [3, 4, 5]).sum() / k
    check("methods", "class quota selects exactly the same number, each function once, with more rare classes", len(chosen) == k == len(set(chosen)) and rare_after > rare_before, f"rare share {rare_before:.2f} -> {rare_after:.2f}")
    check("methods", "class quota still returns the target when one class dominates", len(selection.class_quota(np.tile([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], (300, 1)), k, labeled_counts=counts)) == k)
    logits = torch.randn(32, 6, generator=torch.Generator().manual_seed(0))
    labels = torch.randint(0, 6, (32,), generator=torch.Generator().manual_seed(1))
    ids = np.repeat(np.arange(6), counts)
    weights = losses.balanced_weights(ids, 6)
    check("methods", "weighted cross-entropy equals torch with sklearn balanced weights", torch.isclose(losses.WeightedCrossEntropy(weights)(logits, labels), torch.nn.CrossEntropyLoss(weight=weights)(logits, labels)).item())
    focal = losses.FocalLoss(torch.ones(6), gamma=0.0)(logits, labels)
    check("methods", "focal loss with gamma 0 and alpha 1 equals summed cross-entropy", torch.isclose(focal, torch.nn.functional.cross_entropy(logits, labels, reduction="sum"), rtol=1e-4).item())
    saved = ROOT / "results" / "model_diagnostics" / "reference_model_predictions.csv"
    if saved.exists():
        reference = pd.read_csv(saved)
        reference = reference[reference.split == "test"]
        parent = metrics.parent_scores(reference.true, reference.pred, metrics.parent_mapping())
        old = pd.read_csv(ROOT / "results" / "data_quality" / "parent_level_exploratory_scores.csv")
        old = old[old.model == "full-label CodeBERT"].set_index("level")
        check("methods", "parent-level scores reproduce the earlier analysis", abs(parent["pillar"]["macro_f1"] - old.macro_f1["pillar"]) < 1e-6 and abs(parent["view_1003"]["macro_f1"] - old.macro_f1["view 1003"]) < 1e-6, f"pillar {parent['pillar']['macro_f1']:.4f}, view 1003 {parent['view_1003']['macro_f1']:.4f}")


# ---------------------------------------------------------------- grid, steps and the conditional confirmation choice
def grid_configs():
    grid = paths.read_json(paths.CONFIGS / "experiment_grid.json")
    return grid, {r["run_id"]: runs.full_config({**r["config"], "run_id": r["run_id"]}) for r in grid["runs"]}


@area
def step_matching():
    grid, configs = grid_configs()
    sized = {}

    def plan(config):
        key = (config["protocol"], config["label_fraction"], config["seed"])
        if key not in sized:
            labeled, unlabeled = protocols.Protocol(config["protocol"]).split(config["label_fraction"], config["seed"])
            sized[key] = (len(labeled), len(unlabeled))
        return runs.sizes(config, *sized[key])

    groups = {}
    for config in configs.values():
        if config["method"] in ("ssl", "long_supervised"):
            groups.setdefault((config["protocol"], config["encoder"], config["label_fraction"], config["seed"]), []).append(plan(config))
    keys = ["steps", "max_steps", "evaluation_interval", "evaluations"]
    uneven = [g for g, plans in groups.items() if len({tuple(p[k] for k in keys) for p in plans}) != 1 or plans[0]["evaluations"] != 10 or plans[0]["steps"] != plans[0]["max_steps"]]
    check("steps", "every SSL and step-matched run of one protocol, encoder, budget and seed has the same steps and 10 equal checkpoints", not uneven, f"{len(groups)} groups, uneven: {uneven[:3]}")
    shown = {f: plan(configs[f"controlled-codebert-long-f{f:02d}-s0"])["steps"] for f in [5, 10, 25]}
    ssl = {f: plan(configs[f"controlled-codebert-ssl-f{f:02d}-s0"])["steps"] for f in [5, 10, 25]}
    check("steps", "controlled seed 0: step counts of long and SSL arms", shown == ssl, f"long {shown}, SSL {ssl}")
    log = ROOT / "results" / "task01" / "training_log.csv"
    if log.exists():
        old = pd.read_csv(log)
        same = []
        p = protocols.Protocol("historical")
        for fraction in protocols.LABEL_FRACTIONS:
            labeled, unlabeled = p.split(fraction, 0)
            config = {"run_id": "x", "protocol": "historical", "method": "long_supervised", "label_fraction": fraction, "seed": 0, "step_matching": "epochs"}
            recorded = int(old[(old.train_rows == len(labeled)) & (old.seed == 0)].epochs.iloc[0])
            same.append((runs.sizes(config, len(labeled), len(unlabeled))["epochs"], recorded))
        check("steps", "the historical rule ('epochs') still gives the epochs of the original long runs", all(a == b for a, b in same), same)


@area
def confirmation_choice():
    import select_confirmation_variant as choose_variant

    grid, configs = grid_configs()
    rule = paths.read_json(paths.CONFIGS / "confirmation_selection_rule.json")
    check("confirmation", "three options with 15 SSL runs each; the pool option also has its 15 teachers", [sum(r["tier"] == t for r in grid["runs"]) for t in scheduler.CANDIDATE_TIERS] == [15, 15, 30])
    base = WORK / "choice"
    shutil.rmtree(base, ignore_errors=True)

    def fake(run_id, validation, test, rare=0.1):
        folder = base / run_id
        folder.mkdir(parents=True)
        paths.write_json(folder / "metrics.json", {"full_validation_checkpoint": {"val": {"macro_f1": validation, "rare_f1": rare}, "test": {"macro_f1": test}}})
        paths.write_json(folder / "done.json", {"fingerprint": run_id, "protocol_fingerprint": "p", "files": {"metrics.json": (folder / "metrics.json").stat().st_size}})

    # sslpool has by far the best TEST score; ssllong has the best VALIDATION score.
    values = {"sslclass": (0.050, 0.10), "ssllong": (0.060, 0.02), "sslpool": (0.040, 0.99)}
    names = [(c, f, s) for c in values for f in [5, 10, 25] for s in range(5)]
    for candidate, fraction, seed in names[:-1]:
        fake(f"controlled-codebert-{candidate}-f{fraction:02d}-s{seed}", *values[candidate])
    target = base / "selection.json"
    result = python(EXP / "select_confirmation_variant.py", "--runs", base, "--output", target)
    check("confirmation", "no choice while a candidate run is missing", result.returncode != 0 and not target.exists(), result.stderr.strip()[-80:])
    fake("controlled-codebert-sslpool-f25-s4", *values["sslpool"])
    result = python(EXP / "select_confirmation_variant.py", "--runs", base, "--output", target)
    record_ = paths.read_json(target)
    check("confirmation", "the choice follows validation scores; test scores are ignored", result.returncode == 0 and record_["variant"] == "ssllong", f"chosen: {record_['variant']}")
    result = python(EXP / "select_confirmation_variant.py", "--runs", base, "--output", target)
    check("confirmation", "an existing choice is not overwritten", result.returncode != 0)
    check("confirmation", "tie within the margin: better rare-class score, then the fixed order", choose_variant.choose(rule, {"sslclass": (0.0500, 0.01), "ssllong": (0.0505, 0.03), "sslpool": (0.0400, 0.9)}) == "ssllong" and choose_variant.choose(rule, {"sslclass": (0.05, 0.02), "ssllong": (0.05, 0.02), "sslpool": (0.05, 0.02)}) == "sslclass")

    def planned(tiers, selection_path):
        chosen = scheduler.resolve_tiers(tiers, [], grid, selection_path)
        _, jobs, _ = scheduler.load_jobs(paths.CONFIGS / "experiment_grid.json", chosen, [])
        return chosen, jobs

    def refused(*arguments):
        try:
            planned(*arguments)
        except SystemExit:
            return True
        return False

    check("confirmation", "the improved tier is refused before a choice exists", refused(["confirmation_improved"], base / "none.json"))
    check("confirmation", "a confirm_ tier cannot be named directly", refused(["confirm_sslpool"], target))
    chosen_tiers, jobs = planned(["confirmation_improved"], target)
    check("confirmation", "after the choice only the chosen method (and its teachers) is planned", chosen_tiers == ["confirm_ssllong"] and "confirmation-codebert-ssllong-f05-s0" in jobs and not any("sslpool" in i or "sslclass" in i for i in jobs), f"{len(jobs)} runs: {sorted({j['tier'] for j in jobs.values()})}")


# ---------------------------------------------------------------- checkpoint selection and resume
def fake_checkpoint(folder, step, best=None, optimizer=True, complete=True):
    import torch
    from safetensors.torch import save_file

    path = folder / f"checkpoint-{step}"
    path.mkdir(parents=True)
    save_file({"w": torch.zeros(100)}, path / "model.safetensors")
    if not complete:
        data = (path / "model.safetensors").read_bytes()
        (path / "model.safetensors").write_bytes(data[: len(data) // 2])
    if optimizer:
        torch.save({"s": 1}, path / "optimizer.pt")
        torch.save({"s": 1}, path / "scheduler.pt")
        torch.save({"s": 1}, path / "rng_state.pth")
    paths.write_json(path / "trainer_state.json", {"global_step": step, "best_model_checkpoint": f"/workspace/runs/x/checkpoints/checkpoint-{best}" if best else None})
    return path


@area
def checkpoint_resume():
    """Checkpoint selection and resume (src/training/checkpoints.py): the best checkpoint is kept, a cut-off newest checkpoint is dropped, a lost best checkpoint means a new start."""
    base = WORK / "checkpoint_resume"
    shutil.rmtree(base, ignore_errors=True)
    student = base / "student"
    fake_checkpoint(student / "checkpoints", 10, best=10, optimizer=False)
    fake_checkpoint(student / "checkpoints", 20, best=10)
    fake_checkpoint(student / "checkpoints", 30, best=10, complete=False)
    moved = base / "other" / "student"
    shutil.copytree(student, moved)
    note = checkpoints.prepare_resume(moved / "checkpoints")
    state = checkpoints.read_state(moved / "checkpoints" / "checkpoint-20")
    check("checkpoints", "resume in another folder: the path of the best checkpoint is moved to the new folder", note[0] is not None and Path(state["best_model_checkpoint"]) == moved / "checkpoints" / "checkpoint-10")
    path, note = checkpoints.prepare_resume(student / "checkpoints")
    check("checkpoints", "a cut-off newest checkpoint is removed and the one before is used", path.name == "checkpoint-20" and not (student / "checkpoints" / "checkpoint-30").exists())
    shutil.rmtree(student / "checkpoints" / "checkpoint-10")
    path, note = checkpoints.prepare_resume(student / "checkpoints")
    check("checkpoints", "a lost best checkpoint means a new start, not a silently different model", path is None and not list((student / "checkpoints").iterdir()), note)


# ---------------------------------------------------------------- LLM settings
@area
def llm_settings():
    from training import llm_baseline

    _, configs = grid_configs()
    llm = [c["llm"] for c in configs.values() if c["method"] == "llm"]
    check("llm", "every LLM run has the same pinned revision", len(llm) == 2 and len({x["revision"] for x in llm}) == 1 and len(llm[0]["revision"]) == 40, llm[0]["revision"])
    try:
        llm_baseline.preflight({"name": "x", "revision": None})
        check("llm", "an unpinned model is refused", False)
    except ValueError:
        check("llm", "an unpinned model is refused", True)
    record("llm", "recorded memory check of the LLM run", "SKIPPED", "results/cloud_execution/llm_baseline_check.json is not part of this repository")


# ---------------------------------------------------------------- training smoke tests (small real runs; not part of the portable suite)
def fixture(folder):
    """A very small copy of the controlled protocol: 5 classes, a few functions each."""
    full = protocols.Protocol("controlled")
    counts = full.role("train").label.value_counts()
    classes = sorted([*counts.index[:3], *counts[counts < 50].index[:2]])
    parts = []
    for role, size in [("train", 24), ("val", 8), ("test", 6), ("external", 8)]:
        table = full.functions[(full.functions.role == role) & full.functions.label.isin(classes)]
        group = ["label", "source"] if role == "external" else ["label"]
        parts.append(table.groupby(group).head(size))
    functions = pd.concat(parts).sort_values("role", kind="stable").reset_index(drop=True)
    for column in functions.columns:
        if column.startswith("eval_"):
            functions[column] = functions[column].astype(str) == "True"
    functions.loc[functions.role == "test", "label_historical"] = functions.label
    functions["eval_test"] = functions.role == "test"
    functions["eval_historical_test"] = functions.role == "test"
    target = folder / "controlled"
    target.mkdir(parents=True, exist_ok=True)
    functions.to_csv(target / "functions.csv.gz", index=False)
    stored = pd.read_csv(target / "functions.csv.gz", keep_default_na=False)
    train = stored[stored.role == "train"].reset_index(drop=True)
    val = stored[stored.role == "val"].reset_index(drop=True)
    train_counts = train.label.value_counts()
    budgets, validation = train[["row_id"]].copy(), val[["row_id"]].copy()
    for fraction in protocols.LABEL_FRACTIONS:
        for seed in protocols.SEEDS:
            chosen, _ = protocols.label_budget_order(train, train_counts, fraction, seed)
            budgets[protocols.budget_column(fraction, seed)] = np.where(np.isin(np.arange(len(train)), chosen), "labeled", "unlabeled")
            small, _ = protocols.label_budget_order(val, val.label.value_counts(), fraction, seed)
            validation[protocols.budget_column(fraction, seed)] = np.isin(np.arange(len(val)), small)
    budgets.to_csv(target / "label_budgets.csv.gz", index=False)
    validation.to_csv(target / "validation_budgets.csv.gz", index=False)
    paths.write_json(target / "meta.json", {"name": "controlled", "classes": classes, "rare_classes": [c for c in classes if train_counts[c] < 20], "train_counts": {c: int(train_counts[c]) for c in classes}, "fingerprint": protocols.content_fingerprint(stored, classes)})
    pool, _ = pools.load_pool("controlled")
    sample = pool.head(400)
    (folder / "pool" / "controlled").mkdir(parents=True, exist_ok=True)
    sample.to_csv(folder / "pool" / "controlled" / "pool.csv.gz", index=False)
    paths.write_json(folder / "pool" / "controlled" / "meta.json", {"fingerprint": paths.short_hash("\n".join(sample.row_id + "|" + sample.code_id)), "functions": len(sample)})
    return {"PROJECT_PROTOCOLS": str(folder), "PROJECT_POOL": str(folder / "pool"), "PROJECT_CACHE_DIR": str(WORK / "training_cache"), "PROJECT_EXTERNAL_CODE": str(paths.external_code_file()), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}


def smoke_grid(path, length, precision):
    common = {"protocol": "controlled", "seed": 0, "label_fraction": 0.25, "epochs": 3, "max_length": length, "precision": precision, "learning_rate": 5e-5}
    entries = {
        "sup": {**common, "method": "supervised", "predict": ["val", "test", "external", "unlabeled"], "validation_budget_checkpoint": True, "predict_nonvulnerable_ratio": 3, "keep_model": True},
        "long": {**common, "method": "long_supervised", "evaluations": 3, "predict": ["val", "test", "external", "unlabeled"]},
        "ssl": {**common, "method": "ssl", "teacher": "sup", "evaluations": 3},
        "sslclass": {**common, "method": "ssl", "teacher": "sup", "selector": {"name": "class_quota", "alpha": 0.33}},
        "sslpool": {**common, "method": "ssl", "teacher": "sup", "nonvulnerable_ratio": 3},
        "ssllong": {**common, "method": "ssl", "teacher": "long"},
        "moevd": {**common, "method": "supervised", "loss": "focal", "preprocessing": "clean_lines", "batch_size": 8, "epochs": 1},
        "full": {**common, "method": "full_supervised", "label_fraction": 1, "class_weight_source": "train_set", "epochs": 1},
        "llm": {**common, "method": "llm", "llm": {"name": "mock"}, "shots": 2, "predict": ["test"]},
    }
    needs = {"ssl": ["sup"], "sslclass": ["sup"], "sslpool": ["sup"], "ssllong": ["long"]}
    paths.write_json(path, {"runs": [{"run_id": name, "tier": "core", "depends_on": needs.get(name, []), "estimated_seconds": 60, "config": config} for name, config in entries.items()]})


@area
def training_smoke():
    import torch

    base = WORK / "smoke"
    shutil.rmtree(base, ignore_errors=True)
    env = fixture(base / "data")
    gpu = torch.cuda.is_available()
    length, precision = (128, "bf16") if gpu else (64, "fp32")
    smoke_grid(base / "grid.json", length, precision)
    out = base / "runs"
    order = ["sup", "long", "ssl", "sslclass", "sslpool", "ssllong", "moevd", "full", "llm"]  # teachers first
    codes = {name: python(ROOT / "src" / "training" / "run.py", "--grid", base / "grid.json", "--run-id", name, "--output", out, env=env) for name in order}
    failed = [name for name, finished in codes.items() if finished.returncode]
    detail = codes[failed[0]].stderr[-300:] if failed else ""
    check("training", f"9 small real runs in dependency order ({'GPU' if gpu else 'CPU'}, {precision})", not failed and len(list(out.glob("*/done.json"))) == 9, detail)
    if failed:
        return
    sup = out / "sup"
    results = paths.read_json(sup / "metrics.json")
    check("training", "scores for test, external subsets, parent level and the budget-chosen checkpoint", all(k in results["full_validation_checkpoint"] for k in ["test", "bigvul_original", "megavul_strict"]) and "parent" in results["full_validation_checkpoint"]["test"] and "budget_validation_checkpoint" in results)
    files = {p.name for p in sup.iterdir()}
    check("training", "predictions per function, history and kept teacher model are saved; checkpoints removed", {"predictions_test.npz", "predictions_external.npz", "predictions_unlabeled.npz", "predictions_pool.npz", "history.csv", "model", "done.json"} <= files and "checkpoints" not in files, sorted(files))
    stats = paths.read_json(out / "sslpool" / "pseudo_label_statistics.json")
    check("training", "SSL with a non-vulnerable pool records how many chosen functions are non-vulnerable", stats["candidates_nonvulnerable"] > 0 and "pseudo_nonvulnerable_share" in stats, f"{stats['pseudo_nonvulnerable']} of {stats['pseudo_rows']}")
    counts = {name: paths.read_json(out / name / "pseudo_label_statistics.json")["pseudo_rows"] for name in ["ssl", "sslclass", "sslpool", "ssllong"]}
    check("training", "all SSL arms choose the same number of pseudo-labels", len(set(counts.values())) == 1, counts)
    plans = {name: paths.read_json(out / name / "done.json")["plan"]["steps"] for name in ["long", "ssl"]}
    histories = {name: pd.read_csv(out / name / "history.csv") for name in ["long", "ssl"]}
    rates = {name: h.dropna(subset=["learning_rate"])[["step", "learning_rate"]].round(12).values.tolist() for name, h in histories.items()}
    positions = {name: h.dropna(subset=["eval_macro_f1"]).step.tolist() for name, h in histories.items()}
    check("training", "step-matched and SSL runs: same optimizer steps, same learning rates, same checkpoint positions", plans["long"] == plans["ssl"] and rates["long"] == rates["ssl"] and positions["long"] == positions["ssl"], f"steps {plans}, checkpoints {positions['ssl']}, learning rates {[round(r[1], 8) for r in rates['ssl']]}")
    verified = python(ROOT / "src" / "training" / "verify.py", "--runs", out, env=env)
    check("training", "saved predicted classes reproduce every reported score exactly (all runs, both checkpoints, LLM mock)", verified.returncode == 0 and "9 of 9" in verified.stdout, verified.stdout.strip()[-150:] or verified.stderr[-200:])
    with np.load(out / "sup" / "predictions_test.npz") as data:
        check("training", "prediction files hold identifiers, predicted class numbers and class names", {"row_ids", "predicted_ids", "classes", "probabilities"} <= set(data.files) and len(data["row_ids"]) == len(data["predicted_ids"]))
    collected = python(ROOT / "src" / "training" / "collect.py", "--runs", out, "--output", base / "scores.csv", env=env)
    check("training", "collect.py makes one score table of all runs", collected.returncode == 0 and pd.read_csv(base / "scores.csv").run_id.nunique() == 9, collected.stdout.strip())


    again = python(ROOT / "src" / "training" / "run.py", "--grid", base / "grid.json", "--run-id", "sup", "--output", out, env=env)
    check("training", "a finished run with the same settings is skipped", "already finished" in again.stdout)
    changed = paths.read_json(base / "grid.json")
    next(r for r in changed["runs"] if r["run_id"] == "ssl")["config"]["selector"] = {"name": "global_top", "fraction": 0.3}
    paths.write_json(base / "changed.json", changed)
    code = f"import sys; sys.path.insert(0, r'{ROOT / 'src'}'); from training import run, runs; c = run.load_run_config(r'{base / 'changed.json'}', 'ssl'); f = run.context(c, r'{out}')[3]; print(runs.completed(r'{out}', 'ssl', f) is None)"
    check("training", "a result made with other settings is not reused", python("-c", code, env=env).stdout.strip() == "True")
    code = f"import sys; sys.path.insert(0, r'{ROOT / 'src'}'); from training import encoders as e; s = e.encoder_spec('codebert'); a = e.TokenCache(s, {length}); b = e.TokenCache(s, 32); c = e.TokenCache(s, {length}, 'clean_lines'); print(len({{a.key, b.key, c.key}}), len(a.ids) > 0, len(b.ids))"
    output = python("-c", code, env=env).stdout.split()
    check("training", "token cache: other length or preprocessing gives another cache; saved ids are read again", output == ["3", "True", "0"], output)

    # Interruption and resume.
    interrupted = base / "interrupted"
    first = python(ROOT / "src" / "training" / "run.py", "--grid", base / "grid.json", "--run-id", "long", "--output", interrupted, env={**env, "TRAINING_TEST_STOP_AT_STEP": str(plans["long"] // 2 + 1)})
    kept = list((interrupted / "long" / "checkpoints").glob("checkpoint-*"))
    check("training", "an interrupted run leaves checkpoints and no done.json", first.returncode == 130 and kept and not (interrupted / "long" / "done.json").exists(), f"exit {first.returncode}, {[p.name for p in kept]} {first.stderr[-200:] if first.returncode != 130 else ''}")
    second = python(ROOT / "src" / "training" / "run.py", "--grid", base / "grid.json", "--run-id", "long", "--output", interrupted, env=env)
    done = paths.read_json(interrupted / "long" / "done.json")
    check("training", "the next start continues from the checkpoint", second.returncode == 0 and done and done["timing"]["resumed_from"], done["timing"]["resumed_from"] if done else second.stderr[-300:])
    if done:
        with np.load(interrupted / "long" / "predictions_test.npz") as a, np.load(out / "long" / "predictions_test.npz") as b:
            difference = float(np.abs(a["probabilities"].astype(float) - b["probabilities"].astype(float)).max())
        check("training", "resumed run gives the same test probabilities as the uninterrupted run", difference < 0.02, f"largest difference {difference:.4f}")

    # Real runs interrupted, copied to another folder and continued there.
    pod1, pod2 = base / "pod1" / "runs", base / "pod2"
    shutil.copytree(out / "sup", pod1 / "sup")
    script = ROOT / "src" / "training" / "run.py"
    stops = {"long": {"TRAINING_TEST_STOP_AT_STEP": str(plans["long"] // 2 + 1)}, "ssl": {"TRAINING_TEST_STOP_BEFORE_PREDICTION": "1"}}
    codes = [python(script, "--grid", base / "grid.json", "--run-id", name, "--output", pod1, env={**env, **stop}).returncode for name, stop in stops.items()]
    shutil.copytree(pod1, pod2 / "runs")
    shutil.rmtree(base / "pod1")
    restored = 0
    unfinished = all(runs.completed(pod2 / "runs", name) is None for name in stops)
    check("training", "restored interrupted runs are not marked complete", codes == [130, 130] and restored == 0 and unfinished, f"exit codes {codes}")
    for name in stops:
        result = python(script, "--grid", base / "grid.json", "--run-id", name, "--output", pod2 / "runs", env=env)
        done = paths.read_json(pod2 / "runs" / name / "done.json")
        worst = None
        if done:
            with np.load(pod2 / "runs" / name / "predictions_test.npz") as a, np.load(out / name / "predictions_test.npz") as b:
                worst = float(np.abs(a["probabilities"].astype(float) - b["probabilities"].astype(float)).max())
        expected = "trained model" if name == "ssl" else "checkpoint-"
        check("training", f"{name}: continues from a copy of the run folder in another folder and gives the same predictions", result.returncode == 0 and done is not None and str(done["timing"]["resumed_from"]).startswith(expected) and worst < 0.02, f"resumed from {done['timing']['resumed_from'] if done else None}, largest difference {worst} {result.stderr[-200:] if result.returncode else ''}")

    # Interruption after training, while predictions are made.
    late = base / "late"
    command = [ROOT / "src" / "training" / "run.py", "--grid", base / "grid.json", "--run-id", "sup", "--output", late]
    first = python(*command, env={**env, "TRAINING_TEST_STOP_BEFORE_PREDICTION": "1"})
    second = python(*command, env=env)
    done = paths.read_json(late / "sup" / "done.json")
    check("training", "a stop during prediction resumes from the trained model, without training again", first.returncode == 130 and second.returncode == 0 and done is not None and done["timing"]["resumed_from"] == "trained model", f"exit {first.returncode} and {second.returncode}; {(second.stdout + second.stderr)[-250:] if second.returncode else done['timing']['resumed_from']}")
    if done:
        worst = 0.0
        for name in ["predictions_test.npz", "predictions_budget_test.npz"]:
            with np.load(late / "sup" / name) as a, np.load(out / "sup" / name) as b:
                worst = max(worst, float(np.abs(a["probabilities"].astype(float) - b["probabilities"].astype(float)).max()))
        check("training", "after that resume both checkpoints give the same predictions", worst < 0.02, f"largest difference {worst:.4f}")


@area
def reference_equivalence():
    """Train a small model with train_model of analysis.ipynb and with the new engine, and compare the predictions."""
    import torch

    if not torch.cuda.is_available():
        record("equivalence", "new engine against train_model of the notebook", "SKIPPED", "needs a GPU")
        return
    sys.path.insert(0, str(ROOT / "src" / "model_diagnostics"))
    os.environ["PROJECT_LOCAL_DIR"] = str(WORK / "reference_local")
    import pipeline

    from training import encoders, engine, losses

    # pipeline.py would create folders for models; send everything of this test to the work folder.
    namespace = pipeline.load_namespace()
    namespace["CHECKPOINT_DIR"] = WORK / "reference_checkpoints"
    namespace["RESULTS_DIR"] = WORK / "reference_log"
    train_df = namespace["train_df"]
    subset = train_df.groupby("cwe_label").head(3).reset_index(drop=True)
    val = namespace["val_df"].head(160).reset_index(drop=True)
    test = namespace["test_df"].head(160).reset_index(drop=True)
    namespace["val_df"] = val
    classes = namespace["classes"]
    spec = encoders.encoder_spec("codebert")
    # The same model files for both: the notebook asks for the newest revision, which is the pinned one in the local cache.
    old_trainer, old_history = namespace["train_model"](subset.func, subset.cwe_label, 0, epochs=2)
    old = namespace["predict_proba"](old_trainer, test.func)
    del old_trainer
    torch.cuda.empty_cache()

    cache = encoders.TokenCache(spec, 512, folder=WORK / "reference_cache")
    key = lambda text: paths.short_hash(text)
    cache.add({key(t): t for t in pd.concat([subset.func, val.func, test.func])})
    label2id = {c: i for i, c in enumerate(classes)}
    labels = subset.cwe_label.map(label2id)
    config = runs.full_config({"run_id": "reference", "protocol": "historical", "method": "supervised", "seed": 0, "label_fraction": 1, "epochs": 2, "precision": "fp32", "class_weight_source": "train_set"})
    plan = runs.sizes(config, len(subset), 0)
    engine.seed_everything(0)
    model = encoders.load_model(spec, len(classes))
    val_ids = val.cwe_label.map(label2id).fillna(-1).astype(int).to_numpy()
    trainer, history, _ = engine.train(model, cache.tokenizer, encoders.TokenDataset(cache, [key(t) for t in subset.func], labels), encoders.TokenDataset(cache, [key(t) for t in val.func], val_ids), losses.WeightedCrossEntropy(losses.balanced_weights(labels.to_numpy(), len(classes))), config, plan, WORK / "reference_new", val_ids)
    new = engine.predict_probabilities(trainer.model, encoders.TokenDataset(cache, [key(t) for t in test.func]), cache.tokenizer, 32, "fp32")
    agree = float((old.argmax(axis=1) == new.argmax(axis=1)).mean())
    difference = float(np.abs(old - new).max())
    old_loss = old_history.loss.dropna().round(4).tolist()
    new_loss = [round(h["loss"], 4) for h in history if "loss" in h]
    check("equivalence", "new engine and notebook train_model give the same model on a small set (fp32, seed 0)", agree >= 0.99 and difference < 0.005, f"{len(subset)} training functions; same prediction {agree:.1%}; largest probability difference {difference:.5f}; training loss {old_loss} and {new_loss}")


# ---------------------------------------------------------------- run the chosen tests
PORTABLE = ["syntax", "repository_layout", "configurations", "grid_matches_frozen", "data_protocols", "equivalence_with_original", "selection_losses_metrics", "step_matching", "confirmation_choice", "checkpoint_resume", "llm_settings"]


def run_suite(names, work=None):
    global WORK
    WORK = Path(work) if work else Path(tempfile.mkdtemp(prefix="cwe-tests-"))
    WORK.mkdir(parents=True, exist_ok=True)
    del ROWS[:]
    for name in names:
        print(f"----- {name}", flush=True)
        try:
            AREAS[name]()
        except Exception as error:
            record(name, "test block ran", "FAIL", f"{type(error).__name__}: {error}")
            traceback.print_exc()
    return list(ROWS)


def test_portable_suite(tmp_path):
    rows = run_suite(PORTABLE, tmp_path)
    failed = [r for r in rows if r["result"] == "FAIL"]
    assert not failed, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="all", choices=["all", "portable"])
    parser.add_argument("--results", help="CSV file for the result table (default: <work folder>/test_results.csv)")
    parser.add_argument("--work")
    parser.add_argument("--only", default="", help="run only the areas named here")
    args = parser.parse_args(argv)
    names = [a for a in args.only.split(",") if a] or (PORTABLE + (["training_smoke", "reference_equivalence"] if args.suite == "all" else []))
    rows = run_suite(names, args.work)
    table = pd.DataFrame(rows)
    # No local folders in the saved table.
    table["detail"] = table["detail"].str.replace(str(WORK), "<work>", regex=False).str.replace(str(ROOT), "<repository>", regex=False).str.slice(0, 300)
    target = Path(args.results) if args.results else WORK / "test_results.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    print(table.result.value_counts().to_dict(), "->", target)
    sys.exit(1 if (table.result == "FAIL").any() else 0)


if __name__ == "__main__":
    main()
