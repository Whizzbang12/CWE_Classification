"""Describe one run: which data it uses, how many steps it takes, and whether a finished result can be reused.

This module does not import torch, so the scheduler and the cost estimates can use it quickly.
"""

import math
from pathlib import Path

from . import paths, selection

METHODS = ["supervised", "long_supervised", "full_supervised", "ssl", "llm"]

DEFAULTS = {
    "encoder": "codebert",
    "loss": "weighted_ce",
    "class_weight_source": "labeled",
    "epochs": 10,
    "evaluations": None,
    # "exact": SSL and step-matched supervised runs take exactly the same number of optimizer steps.
    # "epochs": the rule of analysis.ipynb (a rounded number of epochs). Use it only to repeat the historical setup.
    "step_matching": "exact",
    "batch_size": 16,
    "eval_batch_size": 32,
    "learning_rate": 2e-5,
    "warmup": 0.1,
    "max_length": 512,
    "precision": "bf16",
    "preprocessing": "none",
    "teacher": None,
    # "full": the teacher model chosen with the full validation set; "budget": the one chosen with the small set.
    "teacher_checkpoint": "full",
    "selector": {"name": "global_top", "fraction": selection.PSEUDO_FRACTION},
    "nonvulnerable_ratio": 0,
    "predict_nonvulnerable_ratio": 0,
    "validation_budget_checkpoint": False,
    "predict": ["val", "test", "external"],
    "keep_model": False,
}

# These settings do not change the trained model or its predictions.
NOT_IN_FINGERPRINT = {"keep_model", "eval_batch_size"}


def full_config(config):
    out = {**DEFAULTS, **config}
    for key in ["run_id", "protocol", "method", "seed", "label_fraction"]:
        if key not in out:
            raise ValueError(f"Run config has no '{key}'")
    if out["method"] not in METHODS:
        raise ValueError(f"Unknown method {out['method']}")
    if out["method"] == "ssl" and not out["teacher"]:
        raise ValueError(f"{out['run_id']}: an SSL run needs a teacher run")
    return out


def sizes(config, labeled, unlabeled):
    """Training examples, epochs, optimizer steps, and the steps at which the model is checked and saved.

    With exact step matching, an SSL run and its step-matched supervised run get the same `max_steps`,
    so they share the learning-rate schedule, the warm-up and the positions of the checkpoints.
    """
    config = full_config(config)
    pseudo = selection.target_count(unlabeled, config["selector"].get("fraction", selection.PSEUDO_FRACTION))
    batch = config["batch_size"]
    method = config["method"]
    examples = labeled + pseudo if method == "ssl" else labeled
    steps_per_epoch = math.ceil(examples / batch)
    epochs = config["epochs"]
    exact = config["step_matching"] == "exact" and method in ("ssl", "long_supervised")
    if exact:
        steps = math.ceil((labeled + pseudo) / batch) * config["epochs"]
        epochs = math.ceil(steps / steps_per_epoch)
        evaluations = config["evaluations"] or config["epochs"]
        interval = math.ceil(steps / evaluations)
    else:
        if method == "long_supervised":
            # The rule of analysis.ipynb: a rounded number of epochs, close to the steps of the SSL run.
            epochs = round(config["epochs"] * (labeled + pseudo) / labeled)
        steps = steps_per_epoch * epochs
        evaluations = config["evaluations"] or epochs
        interval = steps_per_epoch if not config["evaluations"] else math.ceil(steps / config["evaluations"])
    return {"examples": examples, "pseudo": pseudo, "epochs": epochs, "steps": steps, "max_steps": steps if exact else None, "evaluations": math.ceil(steps / interval), "evaluation_interval": interval}


def run_fingerprint(config, protocol_fingerprint, pool_fingerprint=None, teacher_fingerprint=None):
    config = full_config(config)
    content = {k: v for k, v in config.items() if k not in NOT_IN_FINGERPRINT and k != "run_id"}
    content["encoder_spec"] = config.get("encoder_spec") or config["encoder"]
    return paths.fingerprint({"config": content, "protocol": protocol_fingerprint, "pool": pool_fingerprint, "teacher": teacher_fingerprint})


def run_dir(root, run_id):
    return Path(root) / run_id


def completed(root, run_id, expected_fingerprint=None):
    """The saved 'done' record of a run, or None. A record made with other settings or other data does not count."""
    done = paths.read_json(run_dir(root, run_id) / "done.json")
    if done is None:
        return None
    if expected_fingerprint and done.get("fingerprint") != expected_fingerprint:
        return None
    # Files that cleanup.py removed after a verified download are listed in archived.json.
    archived = paths.read_json(run_dir(root, run_id) / "archived.json", {})
    for name, size in done.get("files", {}).items():
        path = run_dir(root, run_id) / name
        if not path.exists() and archived.get(name) == size:
            continue
        if not path.exists() or path.stat().st_size != size:
            return None
    return done
