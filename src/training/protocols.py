"""Read a data protocol (which function is in which set, with which label) and build the label budgets.

A protocol is a folder in data/manifests/protocols/ with:
- functions.csv.gz: row_id, code_id, source, role, label, label_historical and one True/False column per evaluation set.
  role is train, val, test, extra_test (only in the historical test set) or external (BigVul, MegaVul).
- label_budgets.csv.gz and validation_budgets.csv.gz: which rows carry a label for each fraction and seed.
- meta.json: class list, rare classes, training counts and a fingerprint of the content.
"""

import numpy as np
import pandas as pd

from . import paths

LABEL_FRACTIONS = [0.05, 0.10, 0.25]
SEEDS = [0, 1, 2, 3, 4]
RARE_MAX = 50
MIN_TRAIN = 10


def budget_column(fraction, seed):
    return f"frac{fraction}_seed{seed}"


def label_budget_order(table, counts, fraction, seed):
    """The rule of make_label_split in analysis.ipynb.

    `table` must be in source row order with a column `label`. Returns two lists of row positions, labeled and unlabeled, in the same shuffled order as the original experiment.
    """
    shuffled = table[["label"]].reset_index(drop=True).sample(frac=1, random_state=seed)
    wanted = shuffled["label"].map(lambda label: max(1, int(fraction * counts[label] + 0.5)))
    is_labeled = shuffled.groupby("label").cumcount() < wanted
    return shuffled.index[is_labeled].to_numpy(), shuffled.index[~is_labeled].to_numpy()


def content_fingerprint(functions, classes):
    columns = functions[["row_id", "code_id", "role", "label"]].fillna("")
    return paths.fingerprint({"classes": list(classes), "rows": paths.short_hash("\n".join(map("|".join, columns.astype(str).values.tolist())))})


class Protocol:
    def __init__(self, name, folder=None):
        self.name = name
        self.folder = (folder or paths.PROTOCOLS) / name
        self.meta = paths.read_json(self.folder / "meta.json")
        if self.meta is None:
            raise FileNotFoundError(f"No protocol '{name}' in {self.folder.parent}")
        self.functions = pd.read_csv(self.folder / "functions.csv.gz", keep_default_na=False)
        self.classes = self.meta["classes"]
        self.rare = set(self.meta["rare_classes"])
        self.train_counts = pd.Series(self.meta["train_counts"])
        self.label2id = {label: i for i, label in enumerate(self.classes)}
        found = content_fingerprint(self.functions, self.classes)
        if found != self.meta["fingerprint"]:
            raise ValueError(f"Protocol '{name}' was changed: fingerprint {found} is not {self.meta['fingerprint']}")

    def role(self, name):
        return self.functions[self.functions.role == name].reset_index(drop=True)

    def split(self, fraction, seed):
        """Labeled and unlabeled training rows. The unlabeled table has no label column, so training code cannot read it by mistake."""
        train = self.role("train")
        if fraction >= 1:
            return train, train.iloc[:0][["row_id", "code_id", "source"]]
        labeled, unlabeled = label_budget_order(train, self.train_counts, fraction, seed)
        saved = pd.read_csv(self.folder / "label_budgets.csv.gz").set_index("row_id")[budget_column(fraction, seed)]
        if set(train.row_id.iloc[labeled]) != set(saved.index[saved == "labeled"]):
            raise ValueError("The label budget built here differs from the saved manifest")
        return train.iloc[labeled].reset_index(drop=True), train.iloc[unlabeled][["row_id", "code_id", "source"]].reset_index(drop=True)

    def hidden_labels(self, row_ids):
        """True labels of unlabeled training rows. Use only for statistics after pseudo-labels are chosen."""
        return self.role("train").set_index("row_id").label.reindex(row_ids)

    def validation_budget_mask(self, fraction, seed):
        """True for the validation rows (in role order) that belong to the small, budget-sized validation set."""
        val = self.role("val")
        saved = pd.read_csv(self.folder / "validation_budgets.csv.gz").set_index("row_id")[budget_column(fraction, seed)]
        return saved.reindex(val.row_id).to_numpy().astype(bool)

    def evaluation_sets(self):
        """Names of the True/False columns that define evaluation sets."""
        return [c for c in self.functions.columns if c.startswith("eval_")]


def check_disjoint(protocol):
    """Rows that train a model and rows that test it must not share identifiers or code."""
    train = protocol.role("train")
    problems = []
    for role in ["val", "test", "external"]:
        other = protocol.role(role)
        if role == "external" and not protocol.meta.get("external_code_must_be_disjoint", False):
            continue
        for column in ["row_id", "code_id"]:
            shared = len(set(train[column]) & set(other[column]))
            if shared:
                problems.append(f"{shared} shared {column} between train and {role}")
    assert not np.any(train.label == ""), "A training row has no label"
    return problems
