"""Paired project bootstrap of the differences between methods, as fixed in configs/experiments/analysis_plan.json.

  python src/result_analysis/paired_bootstrap.py
Projects are resampled with replacement. Both methods and all seeds use the same resampled projects. The difference is
computed per seed and then averaged over the seeds inside each resample. Output: results/controlled_experiments/.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

import common
from training import metrics, paths

PLAN = paths.read_json(common.ROOT / "configs" / "experiments" / "analysis_plan.json")
RESAMPLES = PLAN["bootstrap"]["resamples"]
RANDOM_SEED = PLAN["bootstrap"]["random_seed"]
METRICS = ["macro_f1", "rare_f1", "common_f1"]


@lru_cache(maxsize=None)
def project_weights(projects):
    """How often each project appears in each resample. The same projects give the same resamples."""
    random = np.random.default_rng(RANDOM_SEED)
    n = len(projects)
    return random.multinomial(n, np.full(n, 1 / n), size=RESAMPLES).astype(np.float64)


@lru_cache(maxsize=None)
def counts(run_id, evaluation, level, prefix):
    """Per project and class: true positives, predicted and true functions. Plus the point scores."""
    rows = common.evaluation_rows(run_id, evaluation, level, prefix)
    if rows is None or not len(rows):
        return None
    projects = tuple(sorted(set(rows.project)))
    classes = sorted(set(rows.truth))
    p = rows.project.map({name: i for i, name in enumerate(projects)}).to_numpy()
    number = {c: i for i, c in enumerate(classes)}
    t = rows.truth.map(number).to_numpy()
    g = rows.guess.map(number).fillna(-1).to_numpy().astype(int)
    shape = (len(projects), len(classes))
    true, predicted, correct = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(true, (p, t), 1)
    np.add.at(predicted, (p[g >= 0], g[g >= 0]), 1)
    np.add.at(correct, (p[t == g], t[t == g]), 1)
    return {"projects": projects, "classes": classes, "true": true, "predicted": predicted, "correct": correct, "functions": len(rows), "row_ids": tuple(rows.row_id)}


def means(weights, found, rare):
    """Macro, rare and common F1 for every row of `weights`, over the classes present in that resample."""
    true = weights @ found["true"]
    f1 = np.divide(2 * (weights @ found["correct"]), true + weights @ found["predicted"], out=np.zeros_like(true), where=true > 0)
    present = true > 0
    is_rare = np.array([c in rare for c in found["classes"]])
    out = {}
    for name, columns in [("macro_f1", np.ones_like(is_rare)), ("rare_f1", is_rare), ("common_f1", ~is_rare)]:
        use = present & columns
        number = use.sum(axis=1)
        out[name] = np.divide((f1 * use).sum(axis=1), number, out=np.full(len(weights), np.nan), where=number > 0)
    return out


@lru_cache(maxsize=None)
def resampled(run_id, evaluation, level, prefix):
    """(point scores, resampled scores) of one run."""
    found = counts(run_id, evaluation, level, prefix)
    data = common.protocol(common.RUN_ID.match(run_id)["protocol"])
    rare = data.rare if level == "fine" else set()
    point = means(np.ones((1, len(found["projects"]))), found, rare)
    return {k: v[0] for k, v in point.items()}, means(project_weights(found["projects"]), found, rare)


def arm_runs(protocol, encoder, method, fraction):
    table = common.run_table()
    part = table[(table.protocol == protocol) & (table.encoder == encoder) & (table.method == method) & (table.fraction == fraction)]
    return dict(zip(part.seed, part.run_id))


def compare(protocol, encoder, a, b, fractions, evaluation="eval_test", level="fine", prefix="", family="secondary", encoder_b=None, fraction_b=None, seeds_b=None):
    """Rows for each budget and for the mean over the budgets. Difference = a minus b."""
    per_fraction, rows = {}, []
    for fraction in fractions:
        runs_a = arm_runs(protocol, encoder, a, fraction)
        runs_b = arm_runs(protocol, encoder_b or encoder, b, fraction_b or fraction)
        if seeds_b is not None:  # one reference run used for every seed of a
            runs_b = {s: runs_b[seeds_b] for s in runs_a} if seeds_b in runs_b else {}
        seeds = sorted(set(runs_a) & set(runs_b))
        if not seeds:
            continue
        pairs = []
        for seed in seeds:
            x, y = counts(runs_a[seed], evaluation, level, prefix), counts(runs_b[seed], evaluation, level, prefix)
            if x is None or y is None:
                break
            if x["row_ids"] != y["row_ids"]:
                raise ValueError(f"{runs_a[seed]} and {runs_b[seed]} do not cover the same functions")
            pairs.append((resampled(runs_a[seed], evaluation, level, prefix), resampled(runs_b[seed], evaluation, level, prefix), x))
        if len(pairs) != len(seeds):
            continue
        per_fraction[fraction] = {m: {
            "a": np.mean([p[0][0][m] for p in pairs]), "b": np.mean([p[1][0][m] for p in pairs]),
            "seed_differences": np.array([p[0][0][m] - p[1][0][m] for p in pairs]),
            "resampled": np.mean([p[0][1][m] - p[1][1][m] for p in pairs], axis=0),
        } for m in METRICS}
        per_fraction[fraction]["functions"] = pairs[0][2]["functions"]
        per_fraction[fraction]["projects"] = len(pairs[0][2]["projects"])
        per_fraction[fraction]["seeds"] = len(seeds)

    entries = list(per_fraction.items())
    if len(entries) > 1:
        mean = {m: {key: np.mean([e[m][key] for _, e in entries], axis=0) for key in ["a", "b", "seed_differences", "resampled"]} for m in METRICS}
        mean |= {k: entries[0][1][k] for k in ["functions", "projects", "seeds"]}
        entries.append(("mean of budgets", mean))
    for fraction, entry in entries:
        for metric in METRICS:
            values = entry[metric]
            if np.isnan(values["a"]) or np.isnan(values["b"]):
                continue
            sample = values["resampled"][~np.isnan(values["resampled"])]
            low, high = np.quantile(sample, [0.025, 0.975])
            differences = values["seed_differences"]
            spread = differences.std(ddof=1) if len(differences) > 1 else np.nan
            rows.append({"family": family if metric in PLAN["primary_metrics"] else "secondary", "protocol": protocol, "encoder": encoder,
                         "a": a, "b": b if encoder_b is None else f"{encoder_b} {b}", "label_percent": fraction, "evaluation_set": evaluation, "level": level,
                         "checkpoint": "budget_validation" if prefix else "full_validation", "metric": metric,
                         "mean_a": values["a"], "mean_b": values["b"], "difference": values["a"] - values["b"], "ci_low": low, "ci_high": high,
                         "ci_excludes_zero": bool(low > 0 or high < 0),
                         "conclusion": "a higher" if low > 0 else "b higher" if high < 0 else "no clear difference",
                         "seed_differences": " ".join(f"{d:+.5f}" for d in differences), "seeds_with_a_higher": int((differences > 0).sum()), "seeds": entry["seeds"],
                         "cohen_d_of_seed_differences": differences.mean() / spread if spread and not np.isnan(spread) else np.nan,
                         "functions": entry["functions"], "projects": entry["projects"], "resamples_used": len(sample)})
    return rows


def comparisons():
    budgets = [5, 10, 25]
    rows = compare("controlled", "codebert", "ssl", "long", budgets, family="primary")
    main = [("ssl", "sup"), ("long", "sup"), ("sslclass", "long"), ("sslclass", "ssl"), ("ssllong", "long"), ("ssllong", "ssl"), ("sslpool", "long"), ("sslpool", "ssl"), ("moevdrouter", "sup")]
    for a, b in main:
        rows += compare("controlled", "codebert", a, b, budgets)
    for a, b in [("ssl", "long"), ("ssl", "sup"), ("long", "sup")]:
        rows += compare("controlled", "unixcoder", a, b, budgets)
    for method in ["sup", "long", "ssl"]:
        rows += compare("controlled", "unixcoder", method, method, budgets, encoder_b="codebert")
    for name in ["confirmation", "single_label"]:
        for a, b in [("ssl", "long"), ("ssl", "sup"), ("long", "sup"), ("ssllong", "long"), ("ssllong", "ssl"), ("sslclass", "long"), ("sslpool", "long")]:
            rows += compare(name, "codebert", a, b, budgets)
    # Other levels, evaluation sets and the budget-validation checkpoint for the main arms.
    arms = [("ssl", "long"), ("ssl", "sup"), ("long", "sup"), ("ssllong", "long"), ("sslclass", "long"), ("sslpool", "long")]
    for a, b in arms:
        for level in ["pillar", "view_1003"]:
            rows += compare("controlled", "codebert", a, b, budgets, level=level)
        for evaluation in ["eval_historical_test"]:
            rows += compare("controlled", "codebert", a, b, budgets, evaluation=evaluation)
        for source in ["bigvul", "megavul"]:
            for evaluation in ["eval_original", "eval_unseen_in_training_and_validation", "eval_strict"]:
                rows += compare("controlled", "codebert", a, b, budgets, evaluation=f"{source}:{evaluation}")
        rows += compare("controlled", "codebert", a, b, budgets, prefix="budget_")
    # Full-label reference and the language model (one seed each).
    rows += compare("controlled", "unixcoder", "fullsup", "fullsup", [100], encoder_b="codebert")
    rows += compare("controlled", "codebert", "moevdrouter", "fullsup", [100])
    rows += compare("controlled", "llm", "llmzero", "fullsup", [100], encoder_b="codebert")
    rows += compare("controlled", "llm", "llmfew", "sup", [5], encoder_b="codebert")
    return pd.DataFrame(rows)


def check_points():
    """The point scores computed here must equal the reported ones (sklearn definition)."""
    for run in common.run_table().itertuples():
        rows = common.evaluation_rows(run.run_id)
        expected = metrics.scores(rows.truth, rows.guess, common.protocol(run.protocol).rare)
        point = resampled(run.run_id, "eval_test", "fine", "")[0]
        for metric in METRICS:
            if expected[metric] is not None and abs(expected[metric] - point[metric]) > 1e-9:
                raise ValueError(f"{run.run_id} {metric}: {point[metric]} is not {expected[metric]}")


if __name__ == "__main__":
    common.OUTPUT.mkdir(parents=True, exist_ok=True)
    check_points()
    table = comparisons()
    table.to_csv(common.OUTPUT / "paired_bootstrap.csv", index=False)
    show = table[table.family == "primary"][["label_percent", "metric", "mean_a", "mean_b", "difference", "ci_low", "ci_high", "conclusion", "seeds_with_a_higher"]]
    print(show.to_string(index=False))
    print(len(table), "comparison rows")
