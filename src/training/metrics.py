"""Scores with the same definitions as the paper, and the parent-level scores."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import paths


def macro_f1(true, predicted):
    return float(f1_score(true, predicted, labels=sorted(set(true)), average="macro", zero_division=0))


def scores(true, predicted, rare):
    """Macro-F1 over the classes present in `true`, the means over rare and common classes, and accuracy."""
    true, predicted = list(true), list(predicted)
    if not true:
        return {"functions": 0}
    labels = sorted(set(true))
    per_class = f1_score(true, predicted, labels=labels, average=None, zero_division=0)
    is_rare = np.array([label in rare for label in labels])
    return {
        "functions": len(true),
        "classes": len(labels),
        "macro_f1": float(per_class.mean()),
        "rare_f1": float(per_class[is_rare].mean()) if is_rare.any() else None,
        "common_f1": float(per_class[~is_rare].mean()) if (~is_rare).any() else None,
        "accuracy": float(accuracy_score(true, predicted)),
    }


def parent_mapping():
    """pillar and view 1003 parent of each CWE, from results/data_quality/parent_level_mapping.csv."""
    table = pd.read_csv(paths.ROOT / "results" / "data_quality" / "parent_level_mapping.csv", keep_default_na=False)
    return {level: dict(zip(table.cwe, table[column])) for level, column in [("pillar", "pillar"), ("view_1003", "view_1003_class")]}


def parent_scores(true, predicted, mapping):
    """Scores after mapping true and predicted CWEs to parents. Functions whose true CWE has no parent are left out."""
    out = {}
    for level, table in mapping.items():
        pairs = [(table.get(t, ""), table.get(p, "") or "unmapped") for t, p in zip(true, predicted)]
        pairs = [(t, p) for t, p in pairs if t]
        out[level] = scores([t for t, _ in pairs], [p for _, p in pairs], set())
    return out


def evaluate_sets(protocol, rows, predicted, mapping=None):
    """Scores for every evaluation set of the protocol.

    `rows` is the table of predicted functions (a part of protocol.functions) and `predicted` their predicted CWE names.
    The set 'eval_historical_test' is scored with the historical labels; all other sets use the protocol labels.
    """
    rows = rows.reset_index(drop=True)
    predicted = pd.Series(list(predicted))
    result = {}
    for column in protocol.evaluation_sets():
        mask = rows[column].astype(str) == "True"
        if not mask.any():
            continue
        name = column.removeprefix("eval_")
        truth = rows.label_historical if name == "historical_test" else rows.label
        entry = scores(truth[mask], predicted[mask], protocol.rare)
        if mapping:
            entry["parent"] = parent_scores(truth[mask], predicted[mask], mapping)
        result[name] = entry
    return result


def score_sets(protocol, found, mapping):
    """Scores of one checkpoint. `found` maps 'val', 'test' or 'external' to its rows with a column 'predicted'."""
    scored = {}
    for name, table in found.items():
        if name == "val":
            scored["val"] = scores(table.label, table.predicted, protocol.rare)
        elif name == "external":
            for dataset in sorted(set(table.source)):
                part = table[table.source == dataset]
                result = evaluate_sets(protocol, part, part.predicted, mapping)
                scored |= {f"{dataset}_{key}": value for key, value in result.items()}
        else:
            scored |= evaluate_sets(protocol, table, table.predicted, mapping)
    return scored
