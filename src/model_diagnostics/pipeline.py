"""Shared code for training_pipeline_validation.ipynb.

The data, the split and the model code are not copied here. They are read from the existing notebooks and executed, so the checks test the real implementation. Nothing in those notebooks is changed. We only run cells (or single functions) that do not write result files.
"""

import ast
import hashlib
import json
import os
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from transformers import TrainerCallback

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "model_diagnostics"
FIG = ROOT / "figures" / "model_diagnostics"
MODELS = ROOT / "models" / "model_diagnostics"
# Logs and temporary checkpoints stay outside the repository.
LOCAL = Path(os.environ.get("PROJECT_LOCAL_DIR", ROOT / "local"))
LOGS = LOCAL / "logs" / "model_diagnostics"
TEMP = LOCAL / "investigations" / "temporary"
for folder in (OUT, FIG, MODELS, LOGS, TEMP):
    folder.mkdir(parents=True, exist_ok=True)


def log(message):
    """Print a message and add it to the progress log at once."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {message}"
    print(line, flush=True)
    with open(LOGS / "progress.log", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


NOTEBOOKS = {"analysis": ROOT / "src" / "notebooks" / "original" / "analysis.ipynb", "diagnosis": ROOT / "src" / "notebooks" / "diagnostics" / "diagnosis.ipynb"}


def _code_cells(name):
    return nbformat.read(NOTEBOOKS[name], as_version=4).cells


def _run_cell(cells, index, must_contain, namespace):
    source = cells[index].source
    assert must_contain in source, f"Cell {index} changed: '{must_contain}' not found"
    exec(compile(source, f"<cell {index}>", "exec"), namespace)


def _run_function(cells, index, function_name, namespace):
    """Define one function from a cell without running the rest of the cell."""
    tree = ast.parse(cells[index].source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function_name]
    assert len(nodes) == 1, f"{function_name} not found in cell {index}"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), f"<{function_name}>", "exec"), namespace)


def load_namespace():
    """Return a dictionary with the data, the split and the model code of the main experiment.

    Data and split come from diagnosis.ipynb, because its cells only read files. The model code (CodeDataset, WeightedTrainer, train_model) comes from analysis.ipynb, the main experiment.
    """
    ns = {"__name__": "experiment"}
    diagnosis, analysis = _code_cells("diagnosis"), _code_cells("analysis")
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        _run_cell(diagnosis, 3, "from pathlib import Path", ns)
        _run_cell(diagnosis, 5, 'OUT_DIR = RESULTS_DIR / "diagnosis"', ns)
        _run_cell(diagnosis, 7, "MIN_COUNT = 2", ns)
        _run_cell(diagnosis, 9, "SPLIT_SEED = 1060", ns)
        _run_cell(analysis, 1, "import time", ns)
        _run_function(analysis, 3, "set_seed", ns)
        _run_cell(analysis, 9, "class WeightedTrainer", ns)
        _run_function(diagnosis, 11, "scores", ns)
    finally:
        os.chdir(previous)
    # train_model deletes CHECKPOINT_DIR and writes a log into RESULTS_DIR. Point both to a temporary place, so no earlier file can be touched.
    ns["CHECKPOINT_DIR"] = TEMP / "checkpoints"
    ns["RESULTS_DIR"] = TEMP / "training_log"
    return ns


def notebook_source(name, index):
    return _code_cells(name)[index].source


def function_id(text):
    """A stable identifier of one function: the start of the SHA-256 hash of its code."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


class Checks:
    """Collect the result of each automatic check."""

    def __init__(self):
        self.rows = []

    def add(self, area, name, passed, detail=""):
        self.rows.append({"area": area, "check": name, "passed": bool(passed), "detail": str(detail)})
        print(f"[{'PASS' if passed else 'FAIL'}] {area} | {name} | {detail}")

    def table(self):
        return pd.DataFrame(self.rows)


class Progress(TrainerCallback):
    """Write the current epoch, step and remaining time to the progress log, and keep a copy of the classifier weights after each epoch."""

    def __init__(self, title, every=40):
        self.title, self.every = title, every
        self.head_by_epoch = {}

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()
        log(f"{self.title}: start | {state.max_steps} steps | {int(args.num_train_epochs)} epochs")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            elapsed = time.time() - self.start
            remaining = elapsed / state.global_step * (state.max_steps - state.global_step)
            log(f"{self.title}: epoch {state.epoch:.1f} | step {state.global_step}/{state.max_steps} | about {remaining / 60:.1f} min left")

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        self.head_by_epoch[round(state.epoch)] = model.classifier.out_proj.weight.detach().float().cpu().clone()


def cached_fit(name, config, build):
    """Run `build` once and save its predictions. Reuse them only if the saved configuration is the same."""
    table_path, config_path = OUT / "predictions" / f"{name}.csv", OUT / "predictions" / f"{name}.json"
    if table_path.exists() and config_path.exists() and json.loads(config_path.read_text())["config"] == config:
        print(f"{name}: reusing predictions made at {json.loads(config_path.read_text())['finished']}")
        return pd.read_csv(table_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"{name}: start")
    start = time.time()
    table, extra = build()
    table.to_csv(table_path, index=False)
    config_path.write_text(json.dumps({"config": config, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - start, 1), **extra}, indent=2))
    log(f"{name}: done in {time.time() - start:.0f} s")
    return table


def split_scores(ns, name, split, true, pred):
    """Macro-F1, rare F1, common F1 and accuracy, with the same definition as the paper."""
    return ns["scores"](name, split, list(true), list(pred))


def accuracy(true, pred):
    return accuracy_score(list(true), list(pred))


def softmax_losses(logits, labels, weights):
    """Mean cross-entropy without class weights, and the class-weighted mean, from raw model outputs."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_prob[np.arange(len(labels)), labels]
    w = np.asarray(weights)[labels]
    return float(loss.mean()), float((loss * w).sum() / w.sum())
