"""Run one experiment from start to end.

Usage:
  python src/training/run.py --grid configs/experiments/experiment_grid.json --run-id <id>
  python src/training/run.py --config one_run.json
Options: --output <folder for all runs>, --force (run again even if a matching result exists).

The folder <output>/<run_id>/ receives config.json, history.csv, predictions_*.npz, metrics.json and, as the very last file, done.json.
A run without done.json is not finished. An interrupted run continues from its last checkpoint when it is started again.
After training, the chosen model is saved in trained/. A run stopped during prediction loads it and does not train again.
Exit codes: 0 finished, 1 failed, 130 interrupted.
"""

import argparse
import faulthandler
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from training import paths, pool as pools, protocols, runs, selection, storage


def load_run_config(grid_path, run_id):
    grid = paths.read_json(grid_path)
    for run in grid["runs"]:
        if run["run_id"] == run_id:
            return runs.full_config({**grid.get("defaults", {}), **run["config"], "run_id": run_id})
    raise KeyError(f"No run '{run_id}' in {grid_path}")


def save_predictions(folder, name, row_ids, probabilities, dtype, classes):
    """One row per function: its identifier, the predicted class (from full precision) and the probabilities."""
    temporary = paths.temporary_name(folder / f"predictions_{name}.npz")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, row_ids=np.asarray(row_ids, dtype=str), predicted_ids=probabilities.argmax(axis=1).astype(np.int16), classes=np.asarray(classes, dtype=str), probabilities=probabilities.astype(dtype))
    paths.replace(temporary, folder / f"predictions_{name}.npz")


def read_predictions(folder, name):
    with np.load(Path(folder) / f"predictions_{name}.npz", allow_pickle=False) as data:
        return data["row_ids"].astype(str), data["probabilities"]


def context(config, output):
    """Protocol, pool, teacher record and the fingerprint of this run. Nothing here needs a GPU."""
    protocol = protocols.Protocol(config["protocol"])
    pool_table, pool_meta = (None, None)
    if config["nonvulnerable_ratio"] or config["predict_nonvulnerable_ratio"]:
        pool_table, pool_meta = pools.load_pool(config["protocol"])
    teacher = None
    if config["teacher"]:
        teacher = runs.completed(output, config["teacher"])
        if teacher is None:
            raise RuntimeError(f"Teacher run '{config['teacher']}' is not finished")
        for key in ["protocol", "seed", "label_fraction"]:
            if teacher["config"][key] != config[key]:
                raise ValueError(f"Teacher '{config['teacher']}' has another {key}")
        if teacher["protocol_fingerprint"] != protocol.meta["fingerprint"]:
            raise ValueError("The teacher was trained on other data")
    fingerprint = runs.run_fingerprint(config, protocol.meta["fingerprint"], pool_meta["fingerprint"] if pool_meta else None, teacher["fingerprint"] if teacher else None)
    return protocol, pool_table, teacher, fingerprint


def build_training_rows(config, protocol, pool_table, output, folder):
    """The training table (row_id, code_id, source, label) and the unlabeled rows of this run."""
    labeled, unlabeled = protocol.split(config["label_fraction"], config["seed"])
    columns = ["row_id", "code_id", "source", "label"]
    if config["method"] != "ssl":
        return labeled[columns], labeled[columns], unlabeled

    teacher_folder = runs.run_dir(output, config["teacher"])
    prefix = "budget_" if config["teacher_checkpoint"] == "budget" else ""
    ids, probabilities = read_predictions(teacher_folder, f"{prefix}unlabeled")
    if list(ids) != list(unlabeled.row_id):
        raise ValueError("The teacher predictions are not for the same unlabeled rows")
    candidates = unlabeled
    if config["nonvulnerable_ratio"]:
        count = pools.mixture_count(len(unlabeled), config["nonvulnerable_ratio"], len(pool_table))
        extra = pools.sample(pool_table, config["seed"], count)
        pool_ids, pool_probabilities = read_predictions(teacher_folder, f"{prefix}pool")
        if list(pool_ids[:count]) != list(extra.row_id):
            raise ValueError("The teacher predictions do not cover the non-vulnerable sample of this run")
        candidates = pd.concat([unlabeled, extra], ignore_index=True)
        probabilities = np.concatenate([probabilities, pool_probabilities[:count]])

    # Selection sees probabilities and labeled class counts only.
    selector = config["selector"]
    k = selection.target_count(len(unlabeled), selector.get("fraction", selection.PSEUDO_FRACTION))
    counts = labeled.label.value_counts().reindex(protocol.classes, fill_value=0).to_numpy()
    options = {key: value for key, value in selector.items() if key not in ("name", "fraction")}
    chosen = selection.SELECTORS[selector["name"]](probabilities, k, labeled_counts=counts, **options)
    pseudo = candidates.iloc[chosen].reset_index(drop=True)
    predicted = probabilities[chosen].argmax(axis=1)
    pseudo = pseudo.assign(label=[protocol.classes[i] for i in predicted])

    # Statistics only: the true labels are read after the selection is fixed.
    truth = protocol.hidden_labels(pseudo.row_id).map(protocol.label2id).fillna(-1).astype(int).to_numpy()
    vulnerable = pseudo.row_id.isin(set(unlabeled.row_id)).to_numpy()
    rare_ids = [protocol.label2id[c] for c in protocol.rare]
    stats = selection.pseudo_label_statistics(predicted, truth, rare_ids, vulnerable)
    stats |= {"candidates": len(candidates), "candidates_nonvulnerable": len(candidates) - len(unlabeled), "teacher": config["teacher"]}
    paths.write_json(folder / "pseudo_label_statistics.json", stats)
    pd.DataFrame({"row_id": pseudo.row_id, "pseudo_label": pseudo.label, "teacher_confidence": probabilities[chosen].max(axis=1)}).to_csv(folder / "pseudo_labels.csv.gz", index=False)
    return pd.concat([labeled[columns], pseudo[columns]], ignore_index=True), labeled[columns], unlabeled


def execute(config, output, force=False):
    folder = runs.run_dir(output, config["run_id"])
    protocol, pool_table, teacher, fingerprint = context(config, output)
    if not force and runs.completed(output, config["run_id"], fingerprint):
        print(f"{config['run_id']}: already finished with the same settings and data")
        return
    if config["method"] == "llm":
        from training import llm_baseline

        llm_baseline.execute(config, protocol, folder, fingerprint)
        return

    import torch

    from training import encoders, engine, losses, metrics, sources, verify

    folder.mkdir(parents=True, exist_ok=True)
    previous = paths.read_json(folder / "config.json")
    if force or (previous and previous["fingerprint"] != fingerprint):
        # A checkpoint made with other settings or data must not be continued.
        for name in ["checkpoints", "trained", "budget_best", "model"]:
            shutil.rmtree(folder / name, ignore_errors=True)
    (folder / "done.json").unlink(missing_ok=True)
    (folder / "failed.json").unlink(missing_ok=True)

    started = time.time()
    timing = {}
    spec = encoders.encoder_spec(config.get("encoder_spec") or config["encoder"])
    train_rows, labeled, unlabeled = build_training_rows(config, protocol, pool_table, output, folder)
    plan = runs.sizes(config, len(labeled), len(unlabeled))
    roles = protocol.functions.role.value_counts()
    pool_count = pools.mixture_count(len(unlabeled), config["predict_nonvulnerable_ratio"], len(pool_table)) if config["predict_nonvulnerable_ratio"] else 0
    counts = {"val": int(roles.get("val", 0)), "test": int(roles.get("test", 0) + roles.get("extra_test", 0)), "external": int(roles.get("external", 0)), "unlabeled": len(unlabeled), "pool": pool_count}
    already = storage.folder_bytes(folder) / storage.GB
    storage.require(folder, max(0.0, storage.job_peak_gb(config, counts) - already), float(os.environ.get("PROJECT_DISK_MARGIN_GB", 1.0)), config["run_id"])
    if config["method"] == "ssl" and len(train_rows) != plan["examples"]:
        raise ValueError("The number of training examples differs from the plan")
    paths.write_json(folder / "config.json", {"config": config, "fingerprint": fingerprint, "protocol_fingerprint": protocol.meta["fingerprint"], "plan": plan, "classes": protocol.classes, "encoder": spec})

    # Prediction sets
    val = protocol.role("val")
    test = protocol.functions[protocol.functions.role.isin(["test", "extra_test"])].reset_index(drop=True)
    external = protocol.role("external")
    sets = {name: table for name, table in [("val", val), ("test", test), ("external", external)] if name in config["predict"] and len(table)}
    if "unlabeled" in config["predict"]:
        sets["unlabeled"] = unlabeled
    if config["predict_nonvulnerable_ratio"]:
        count = pools.mixture_count(len(unlabeled), config["predict_nonvulnerable_ratio"], len(pool_table))
        sets["pool"] = pools.sample(pool_table, config["seed"], count)

    tick = time.time()
    cache = encoders.TokenCache(spec, config["max_length"], config["preprocessing"])
    needed = pd.concat([t[["row_id", "code_id", "source"]] for t in [train_rows, val, *sets.values()]])
    missing = cache.missing(needed.code_id)
    if missing:
        cache.add(sources.codes_for(needed[needed.code_id.isin(set(missing))]))
    timing["tokens_seconds"] = round(time.time() - tick, 1)

    label_ids = train_rows.label.map(protocol.label2id)
    if label_ids.isna().any():
        raise ValueError("A training label is not in the class list")
    weight_ids = label_ids if config["class_weight_source"] == "train_set" else labeled.label.map(protocol.label2id)
    number = len(protocol.classes)
    if config["loss"] == "focal":
        loss_function = losses.FocalLoss(losses.inverse_frequency_alpha(weight_ids.to_numpy(), number), gamma=config.get("focal_gamma", 1.0))
    else:
        loss_function = losses.WeightedCrossEntropy(losses.balanced_weights(weight_ids.to_numpy(), number))

    tick = time.time()
    engine.seed_everything(config["seed"])
    model = encoders.load_model(spec, number)
    timing["model_seconds"] = round(time.time() - tick, 1)

    val_ids = val.label.map(protocol.label2id).to_numpy()
    budget_mask = None
    if config["validation_budget_checkpoint"] and config["label_fraction"] < 1:
        budget_mask = protocol.validation_budget_mask(config["label_fraction"], config["seed"])
    callbacks = []
    if os.environ.get("TRAINING_TEST_STOP_AT_STEP"):
        callbacks.append(engine.StopAtStep(int(os.environ["TRAINING_TEST_STOP_AT_STEP"])))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # trained.json is written after the model, so its presence means that the saved model is complete.
    marker = folder / "trained" / "trained.json"
    trained = paths.read_json(marker)
    if trained:
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(folder / "trained" / "model")
        timing |= {"training_seconds": trained["training_seconds"], "resumed_from": "trained model"}
    else:
        tick = time.time()
        trainer, history, resumed = engine.train(
            model, cache.tokenizer,
            encoders.TokenDataset(cache, train_rows.code_id, label_ids),
            encoders.TokenDataset(cache, val.code_id, val_ids),
            loss_function, config, plan, folder, val_ids, budget_mask, callbacks,
        )
        timing["training_seconds"] = round(time.time() - tick, 1)
        timing["resumed_from"] = Path(resumed).name if resumed else None
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        model = trainer.model
        shutil.rmtree(folder / "trained", ignore_errors=True)
        model.save_pretrained(folder / "trained" / "model")
        trained = {"best_validation_macro_f1": trainer.state.best_metric, "best_step": trainer.state.best_global_step, "training_seconds": timing["training_seconds"]}
        paths.write_json(marker, trained)
        # The checkpoints are not needed any more; predictions can take long and need no extra space.
        shutil.rmtree(folder / "checkpoints", ignore_errors=True)
        del trainer
    if os.environ.get("TRAINING_TEST_STOP_BEFORE_PREDICTION"):
        raise KeyboardInterrupt("stopped for a test before prediction")

    mapping = metrics.parent_mapping()

    def predict_and_score(model, prefix, names):
        found = {}
        for name in names:
            table = sets[name]
            probabilities = engine.predict_probabilities(model, encoders.TokenDataset(cache, table.code_id), cache.tokenizer, config["eval_batch_size"], config["precision"])
            keep_exact = name in ("unlabeled", "pool")
            save_predictions(folder, f"{prefix}{name}", table.row_id, probabilities, np.float32 if keep_exact else np.float16, protocol.classes)
            if not keep_exact:
                # The scores are computed from the saved classes, so the files reproduce them exactly.
                found[name] = verify.load_predictions(folder, protocol, name, prefix)
        return metrics.score_sets(protocol, found, mapping)

    tick = time.time()
    results = {"full_validation_checkpoint": predict_and_score(model, "", list(sets))}
    results["best_validation_macro_f1"] = trained["best_validation_macro_f1"]
    results["best_step"] = trained["best_step"]
    if config["keep_model"]:
        model.save_pretrained(folder / "model")
        cache.tokenizer.save_pretrained(folder / "model")
    if budget_mask is not None:
        from transformers import AutoModelForSequenceClassification

        budget = AutoModelForSequenceClassification.from_pretrained(folder / "budget_best" / "model")
        results["budget_validation_checkpoint"] = predict_and_score(budget, "budget_", [n for n in sets if n in ("val", "test", "external", "unlabeled")])
        results["budget_validation_choice"] = paths.read_json(folder / "budget_best" / "model" / "choice.json")
    timing["prediction_seconds"] = round(time.time() - tick, 1)
    if torch.cuda.is_available():
        timing["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    paths.write_json(folder / "metrics.json", results)

    shutil.rmtree(folder / "checkpoints", ignore_errors=True)
    shutil.rmtree(folder / "trained", ignore_errors=True)
    shutil.rmtree(folder / "budget_best", ignore_errors=True)
    timing["total_seconds"] = round(time.time() - started, 1)
    finish(folder, config, fingerprint, protocol, plan, timing, engine.environment())


def finish(folder, config, fingerprint, protocol, plan, timing, environment):
    """done.json lists every result file with its size and is written last.

    A kept model is not listed: results stay valid when the models are left out of the download.
    """
    files = {p.relative_to(folder).as_posix(): p.stat().st_size for p in sorted(folder.rglob("*")) if p.is_file() and p.relative_to(folder).parts[0] != "model" and p.name not in ("done.json", "running.json", "log.txt", "progress.json", "failed.json") and not p.name.endswith(".tmp")}
    paths.write_json(folder / "done.json", {"run_id": config["run_id"], "fingerprint": fingerprint, "protocol_fingerprint": protocol.meta["fingerprint"], "config": config, "plan": plan, "timing": timing, "environment": environment, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files})
    print(f"{config['run_id']}: finished in {timing.get('total_seconds', 0):.0f} s")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid")
    parser.add_argument("--run-id")
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    # Print a trace if the process dies from a crash inside a library.
    faulthandler.enable()
    if args.config:
        config = runs.full_config(json.loads(Path(args.config).read_text(encoding="utf-8")))
    else:
        config = load_run_config(args.grid, args.run_id)
    output = Path(args.output) if args.output else paths.output_dir()
    folder = runs.run_dir(output, config["run_id"])
    try:
        execute(config, output, args.force)
    except KeyboardInterrupt as error:
        print(f"{config['run_id']}: interrupted ({error})")
        return 130
    except Exception as error:
        folder.mkdir(parents=True, exist_ok=True)
        paths.write_json(folder / "failed.json", {"run_id": config["run_id"], "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
