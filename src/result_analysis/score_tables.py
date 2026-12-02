"""Score tables, chance reference, design checks and pseudo-label statistics.

  python src/result_analysis/score_tables.py
Output: results/controlled_experiments/
"""

import numpy as np
import pandas as pd

import common
from training import collect, metrics, paths

GROUP = ["protocol", "encoder", "method", "label_fraction", "checkpoint", "evaluation_set", "level"]
VALUES = ["macro_f1", "rare_f1", "common_f1", "accuracy"]


def score_tables():
    table = collect.collect(common.RUNS)
    ids = table.run_id.map(lambda r: common.RUN_ID.match(r)["method"])
    table["method"] = ids
    table["encoder"] = table.run_id.map(lambda r: common.RUN_ID.match(r)["encoder"])
    table["label_fraction"] = table.label_fraction.fillna(1.0)
    table.loc[table.method == "fullsup", "label_fraction"] = 1.0
    table.loc[table.run_id.str.contains("-full-s"), "label_fraction"] = 1.0
    table.to_csv(common.OUTPUT / "scores_by_run.csv", index=False)
    grouped = table.groupby(GROUP, dropna=False)
    summary = grouped[VALUES].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.assign(seeds=grouped.seed.nunique(), functions=grouped.functions.first(), classes=grouped.classes.first()).reset_index()
    summary.to_csv(common.OUTPUT / "scores_mean_sd.csv", index=False)


def chance_reference(draws=300):
    """Scores of predictions that ignore the code: uniform random class, training-frequency random class, most frequent class.

    Computed for the fine test set and also for the parent levels and the external sets, with the same mapping as the models.
    """
    sets = [("eval_test", "fine"), ("eval_test", "pillar"), ("eval_test", "view_1003")]
    sets += [(f"{source}:{subset}", "fine") for source in ["bigvul", "megavul"] for subset in ["eval_original", "eval_strict"]]
    rows = []
    for name in ["controlled", "confirmation", "single_label"]:
        random = np.random.default_rng(20261130)
        data = common.protocol(name)
        classes = np.array(data.classes)
        frequency = data.train_counts.reindex(classes).to_numpy(float)
        frequency /= frequency.sum()
        for evaluation, level in sets:
            column = evaluation.split(":")[-1]
            part = data.functions[data.functions.role.isin(["external"] if ":" in evaluation else ["test"])]
            if ":" in evaluation:
                part = part[part.source == evaluation.split(":")[0]]
            truth = part[part[column].astype(str) == "True"].label
            table = None if level == "fine" else common.parent_mapping()[level]
            keep = np.ones(len(truth), bool)
            if table:
                truth = truth.map(lambda c: table.get(c, ""))
                keep = (truth != "").to_numpy()
            truth = truth.to_numpy()[keep]
            rare = data.rare if level == "fine" else set()
            answers = {c: (c if table is None else table.get(c, "") or "unmapped") for c in classes}
            translate = np.array([answers[c] for c in classes])
            kinds = [("uniform random", None, draws), ("training-frequency random", frequency, draws), (f"always {data.train_counts.idxmax()}", np.eye(len(classes))[list(classes).index(data.train_counts.idxmax())], 1)]
            for kind, share, number in kinds:
                found = [metrics.scores(truth, translate[random.choice(len(classes), len(keep), p=share)][keep], rare) for _ in range(number)]
                row = {"protocol": name, "evaluation_set": evaluation, "level": level, "reference": kind, "functions": len(truth)}
                for v in VALUES:
                    values = [f[v] for f in found if f[v] is not None]
                    if values:
                        row[v] = float(np.mean(values))
                        row[f"{v}_p97.5"] = float(np.quantile(values, 0.975))
                rows.append(row)
    pd.DataFrame(rows).to_csv(common.OUTPUT / "chance_reference.csv", index=False)


def design_checks():
    """Optimizer steps, checkpoint positions and plan of every trained run, and whether compared arms match."""
    rows = []
    for run in common.run_table().itertuples():
        done = paths.read_json(run.folder / "done.json")
        if run.encoder == "llm":
            continue
        history = pd.read_csv(run.folder / "history.csv")
        checks = history[history.get("eval_macro_f1").notna()] if "eval_macro_f1" in history else history.iloc[:0]
        plan, config = done["plan"], done["config"]
        rows.append({"run_id": run.run_id, "protocol": run.protocol, "encoder": run.encoder, "method": run.method, "fraction": run.fraction, "seed": run.seed,
                     "labeled_examples": plan.get("examples"), "pseudo_examples": plan.get("pseudo"), "epochs": plan.get("epochs"), "optimizer_steps": plan.get("steps"),
                     "checkpoint_steps": " ".join(str(int(s)) for s in checks.step), "loss": config.get("loss"), "class_weight_source": config.get("class_weight_source"),
                     "learning_rate": config.get("learning_rate"), "warmup": config.get("warmup"), "batch_size": config.get("batch_size"), "precision": config.get("precision"),
                     "teacher": config.get("teacher"), "torch": done["environment"].get("torch"), "gpu": done["environment"].get("gpu"),
                     "training_seconds": done["timing"].get("training_seconds"), "total_seconds": done["timing"].get("total_seconds")})
    table = pd.DataFrame(rows)
    table.to_csv(common.OUTPUT / "run_design.csv", index=False)

    matched = []
    arms = table[table.method.isin(["long", "ssl", "sslclass", "ssllong", "sslpool"])]
    for key, group in arms.groupby(["protocol", "encoder", "fraction", "seed"]):
        matched.append(dict(zip(["protocol", "encoder", "fraction", "seed"], key), arms=" ".join(sorted(group.method)),
                            steps=" ".join(map(str, sorted(set(group.optimizer_steps)))), same_steps=group.optimizer_steps.nunique() == 1,
                            same_checkpoint_steps=group.checkpoint_steps.nunique() == 1,
                            same_loss_and_schedule=len(group[["loss", "class_weight_source", "learning_rate", "warmup", "batch_size"]].drop_duplicates()) == 1))
    pd.DataFrame(matched).to_csv(common.OUTPUT / "step_matching_check.csv", index=False)


def pseudo_labels():
    """Retrospective use of the hidden true labels. Nothing here was available to training or selection."""
    rows, classes = [], []
    for run in common.run_table().itertuples():
        path = run.folder / "pseudo_label_statistics.json"
        if not path.exists():
            continue
        stats = paths.read_json(path)
        data = common.protocol(run.protocol)
        chosen = pd.read_csv(run.folder / "pseudo_labels.csv.gz", keep_default_na=False)
        covered = set(chosen.pseudo_label)
        rows.append({"run_id": run.run_id, "protocol": run.protocol, "encoder": run.encoder, "method": run.method, "fraction": run.fraction, "seed": run.seed, **stats,
                     "classes_covered": len(covered - {""}), "rare_classes_covered": len(covered & data.rare), "classes_total": len(data.classes), "rare_classes_total": len(data.rare),
                     "confidence_mean": chosen.teacher_confidence.mean(), "confidence_median": chosen.teacher_confidence.median(), "confidence_min": chosen.teacher_confidence.min()})
        if run.method != "long":
            counts = chosen.pseudo_label.value_counts()
            for label in data.classes:
                classes.append({"protocol": run.protocol, "encoder": run.encoder, "method": run.method, "fraction": run.fraction, "seed": run.seed, "label": label, "rare": label in data.rare, "pseudo_labels": int(counts.get(label, 0))})
    table = pd.DataFrame(rows)
    table.to_csv(common.OUTPUT / "pseudo_label_by_run.csv", index=False)
    keys = ["protocol", "encoder", "method", "fraction"]
    numbers = table.select_dtypes("number").columns.difference(["seed", "fraction"])
    table.groupby(keys)[list(numbers)].mean().reset_index().to_csv(common.OUTPUT / "pseudo_label_summary.csv", index=False)
    pd.DataFrame(classes).groupby(keys + ["label", "rare"]).pseudo_labels.mean().reset_index().to_csv(common.OUTPUT / "pseudo_label_class_distribution.csv", index=False)


if __name__ == "__main__":
    common.OUTPUT.mkdir(parents=True, exist_ok=True)
    score_tables()
    chance_reference()
    design_checks()
    pseudo_labels()
    print("tables written to", common.OUTPUT)
