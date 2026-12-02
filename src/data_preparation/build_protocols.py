"""Build the data protocols for the remaining experiments and check them against the earlier manifests.

Run on the computer that has the data quality cache (src/data_quality). No GPU is needed.
  python src/data_preparation/build_protocols.py

Protocols:
- historical:   the setup of the paper (split seed 1060, rarest-CWE rule with frequencies over all data, no duplicate rule).
- controlled:   proposed primary setup (same project split, duplicate rule, rarest-CWE rule with TRAINING frequencies only).
- confirmation: the predefined second split (seed 2026) with the same rules as 'controlled'.
- single_label: alternative labeling rule (split 1060, duplicate rule, functions with exactly one CWE).
Written files hold identifiers, labels and flags only, never code.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_quality"))
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd

import common
import policy
from training import paths, protocols

OUT = paths.PROTOCOLS
RESULTS = paths.ROOT / "results" / "experimental_design"
EXTERNAL_FLAGS = ["eval_original", "eval_unseen_in_training", "eval_unseen_in_training_and_validation", "eval_strict"]

near = policy.load_near_pairs()
index = pd.read_csv(common.DQ / "vulnerable_function_index.csv", keep_default_na=False)
dv_all = index[index.dataset == "diversevul"]
matches = pd.read_csv(common.DQ / "external_project_matches.csv")

historical_data = common.experiment_table()
split_1060 = common.project_assignment(historical_data.project, common.SPLIT_SEED)
split_2026 = pd.read_csv(common.DESIGN / "second_split_projects.csv").set_index("project").split
labeled = common.labeled_diversevul()
historical_table, historical_counts, _ = common.eligible(historical_data)
historical_test = historical_table[historical_table.split == "test"].set_index("row_id")

external_raw = []
dv_space = set(common.vulnerable("diversevul", columns=["space_id"]).space_id)
for name in ["bigvul", "megavul"]:
    every = set(common.vulnerable(name, columns=["cwes"]).cwes.explode().dropna())
    frame, _ = policy.original_external_set(name, dv_space, every)
    external_raw.append(frame.assign(dataset=name))
external_raw = pd.concat(external_raw, ignore_index=True)


def with_split(split_of_project):
    data = labeled.assign(split=labeled.project.map(split_of_project))
    return data.dropna(subset=["split"]).reset_index(drop=True)


def training_labels(data, rule):
    """Choose one label per function. Only training rows are used to count how frequent a CWE is."""
    if rule == "single_label":
        data = data[data.cwes.map(len) == 1]
        return data.assign(cwe_label=data.cwes.map(lambda c: c[0]))
    frequency = data[data.split == "train"].cwes.explode().value_counts()
    seen = data.cwes.map(lambda c: [x for x in c if frequency.get(x, 0) > 0] or list(c))
    return data.assign(cwe_label=seen.map(lambda c: common.pick_label(c, frequency)))


def build(name, split_of_project, rule, description, compare_with_historical):
    if rule == "historical":
        table, counts, rare = common.eligible(historical_data)
    else:
        data = with_split(split_of_project)
        kept = policy.apply_duplicate_policy(data.assign(cwe_label=""), near)
        data = data[data.row_id.isin(set(kept.row_id[kept.keep]))]
        table, counts, rare = common.eligible(training_labels(data, rule))
    classes = sorted(counts.index)

    functions = table.rename(columns={"split": "role", "cwe_label": "label"})[["row_id", "code_id", "role", "label"]].assign(source="diversevul")
    functions["label_historical"] = ""
    functions["eval_test"] = functions.role == "test"
    if rule == "historical":
        functions.loc[functions.role == "test", "label_historical"] = functions.label
        filtered = pd.read_csv(common.DQ / "duplicate_filtered_manifest.csv")
        functions["eval_duplicate_filtered_test"] = functions.eval_test & functions.row_id.isin(set(filtered.row_id[filtered.keep]))
    elif compare_with_historical:
        # The paper's test functions with the paper's labels, so that new models can be compared with old results.
        old = historical_test[historical_test.cwe_label.isin(classes)]
        extra = old[~old.index.isin(functions.row_id[functions.role == "test"])]
        extra_rows = pd.DataFrame({"row_id": extra.index, "code_id": extra.code_id.to_numpy(), "role": "extra_test", "label": "", "source": "diversevul", "label_historical": "", "eval_test": False})
        functions = pd.concat([functions[~functions.row_id.isin(set(extra.index))], extra_rows], ignore_index=True)
        in_old = functions.role.isin(["test", "extra_test"]) & functions.row_id.isin(set(old.index))
        functions.loc[in_old, "label_historical"] = functions.row_id[in_old].map(old.cwe_label)
        functions["eval_historical_test"] = in_old

    external = external_raw[external_raw.cwe_label.isin(classes)].reset_index(drop=True)
    flagged = policy.flag_external(external, matches, split_of_project, dv_all, near)
    rows = pd.DataFrame({"row_id": flagged.row_id, "code_id": flagged.code_id, "role": "external", "label": flagged.cwe_label, "source": flagged.dataset, "label_historical": ""})
    for subset, column in zip(policy.SUBSETS, EXTERNAL_FLAGS):
        rows[column] = flagged[subset].to_numpy()
    functions = pd.concat([functions, rows], ignore_index=True)
    for column in functions.columns:
        if column.startswith("eval_"):
            functions[column] = functions[column].astype("boolean").fillna(False).astype(bool)
    functions = functions[["row_id", "code_id", "source", "role", "label", "label_historical", *[c for c in functions.columns if c.startswith("eval_")]]]

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    common.save(functions, folder / "functions.csv.gz", compression={"method": "gzip", "mtime": 0})

    train = table[table.split == "train"].reset_index(drop=True)
    val = table[table.split == "val"].reset_index(drop=True)
    budgets, validation = train[["row_id"]].copy(), val[["row_id"]].copy()
    rows = []
    for fraction in protocols.LABEL_FRACTIONS:
        for seed in protocols.SEEDS:
            column = protocols.budget_column(fraction, seed)
            chosen, _ = protocols.label_budget_order(train.rename(columns={"cwe_label": "label"}), counts, fraction, seed)
            state = np.full(len(train), "unlabeled", dtype=object)
            state[chosen] = "labeled"
            budgets[column] = state
            small, _ = protocols.label_budget_order(val.rename(columns={"cwe_label": "label"}), val.cwe_label.value_counts(), fraction, seed)
            mask = np.zeros(len(val), dtype=bool)
            mask[small] = True
            validation[column] = mask
            rows.append({"protocol": name, "label_fraction": fraction, "seed": seed, "labeled": len(chosen), "unlabeled": len(train) - len(chosen), "rare_labeled": int(train.cwe_label.iloc[chosen].isin(rare).sum()), "validation_full": len(val), "validation_budget": int(mask.sum())})
    common.save(budgets, folder / "label_budgets.csv.gz", compression={"method": "gzip", "mtime": 0})
    common.save(validation, folder / "validation_budgets.csv.gz", compression={"method": "gzip", "mtime": 0})

    stored = pd.read_csv(folder / "functions.csv.gz", keep_default_na=False)
    shared = stored[(stored.role == "test") & (stored.label_historical != "")]
    meta = {
        "name": name,
        "description": description,
        "diversevul": {"repository": common.DIVERSEVUL_REPO, "revision": common.DIVERSEVUL_REVISION},
        "classes": classes,
        "rare_classes": sorted(rare),
        "train_counts": {c: int(counts[c]) for c in classes},
        "functions_per_role": {k: int(v) for k, v in stored.role.value_counts().items()},
        "test_labels_that_differ_from_historical": int((shared.label != shared.label_historical).sum()),
        "classes_equal_to_historical": classes == sorted(historical_counts.index),
        "external_code_must_be_disjoint": False,
        "fingerprint": protocols.content_fingerprint(stored, classes),
    }
    paths.write_json(folder / "meta.json", meta)
    return meta, table, rows, flagged


def overlap(name, table, flagged):
    rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        x, y = table[table.split == a], table[table.split == b]
        in_x, in_y = set(x.norm_id), set(y.norm_id)
        crossing = (near.norm_id_a.isin(in_x) & near.norm_id_b.isin(in_y)) | (near.norm_id_b.isin(in_x) & near.norm_id_a.isin(in_y))
        rows.append({"protocol": name, "sets": f"{a} and {b}", "shared_row_ids": len(set(x.row_id) & set(y.row_id)), "shared_projects": len(set(x.project) & set(y.project)), "shared_normalized_project_names": len(set(x.project.map(common.normalize_project)) & set(y.project.map(common.normalize_project))), "shared_commits": len(set(x.commit_id) & set(y.commit_id) - {""}), "identical_normalized_codes": len(in_x & in_y), "near_duplicate_pairs": int(crossing.sum())})
    strict = flagged[flagged.set_strict]
    train = table[table.split == "train"]
    rows.append({"protocol": name, "sets": "train and strict external", "shared_row_ids": 0, "shared_commits": len(set(train.commit_id) & set(strict.commit_id) - {""}), "identical_normalized_codes": len(set(train.norm_id) & set(strict.norm_id))})
    return rows


SPECS = [
    ("historical", split_1060, "historical", "Setup of the paper: split seed 1060, rarest CWE with frequencies over all data, no duplicate rule.", False),
    ("controlled", split_1060, "rarest", "Proposed primary setup: split seed 1060, duplicate rule, rarest CWE with training frequencies only.", True),
    ("confirmation", split_2026, "rarest", "Predefined second split (seed 2026), duplicate rule, rarest CWE with training frequencies only.", False),
    ("single_label", split_1060, "single_label", "Alternative labeling rule: split seed 1060, duplicate rule, only functions with exactly one CWE.", False),
]

budget_rows, overlap_rows, summary, tables = [], [], [], {}
for name, split_of_project, rule, description, compare in SPECS:
    meta, table, rows, flagged = build(name, split_of_project, rule, description, compare)
    tables[name] = table
    budget_rows += rows
    overlap_rows += overlap(name, table, flagged)
    roles = meta["functions_per_role"]
    summary.append({"protocol": name, "classes": len(meta["classes"]), "rare_classes": len(meta["rare_classes"]), "train": roles["train"], "val": roles["val"], "test": roles["test"], "external": roles.get("external", 0), "strict_external": int(flagged.set_strict.sum()), "test_labels_different_from_historical": meta["test_labels_that_differ_from_historical"], "same_classes_as_historical": meta["classes_equal_to_historical"], "fingerprint": meta["fingerprint"], "description": description})
    print(name, roles, "classes", len(meta["classes"]))

# Checks against the manifests of the data quality and experimental design work.
checks = []


def check(name, passed, detail=""):
    checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})
    print("PASS" if passed else "FAIL", name, detail)


hist = protocols.Protocol("historical")
old = pd.read_csv(common.DQ / "labeled_pool_manifest.csv")
new = pd.read_csv(OUT / "historical" / "label_budgets.csv.gz")
check("historical label budgets equal labeled_pool_manifest.csv", old.drop(columns="cwe_label").equals(new))
check("historical labels equal labeled_pool_manifest.csv", old.set_index("row_id").cwe_label.equals(hist.role("train").set_index("row_id").label.rename("cwe_label")))
old = pd.read_csv(common.DESIGN / "validation_budget_manifest_original.csv").drop(columns="cwe_label")
check("historical validation budgets equal validation_budget_manifest_original.csv", old.equals(pd.read_csv(OUT / "historical" / "validation_budgets.csv.gz")))
old = pd.read_csv(common.DQ / "external_evaluation_manifest.csv").set_index("row_id").sort_index()
new = hist.role("external").set_index("row_id").sort_index()
check("historical external functions equal external_evaluation_manifest.csv", old.index.equals(new.index) and (old.cwe_label == new.label).all(), f"{len(new)} rows")
check("historical external subsets equal external_evaluation_manifest.csv", all((old[s] == (new[c].astype(str) == "True")).all() for s, c in zip(policy.SUBSETS, EXTERNAL_FLAGS)))
project_split = pd.read_csv(common.RESULTS / "project_split.csv").set_index("project").split
check("split 1060 equals results/project_split.csv", split_1060.sort_index().eq(project_split.sort_index()).all() and len(split_1060) == len(project_split))
second = pd.read_csv(common.DESIGN / "second_split_manifest.csv")
expected = tables["confirmation"].set_index("row_id").split
joined = second.set_index("row_id").split.reindex(expected.index)
check("confirmation project assignment equals second_split_manifest.csv", (joined.dropna() == expected[joined.notna()]).all(), f"{int(joined.notna().sum())} rows compared")
filtered = pd.read_csv(common.DQ / "duplicate_filtered_manifest.csv")
dropped = set(filtered.row_id[~filtered.keep])
check("controlled keeps no row that the duplicate rule removed", not dropped & set(tables["controlled"].row_id))
for name in ["controlled", "confirmation", "single_label"]:
    part = [r for r in overlap_rows if r["protocol"] == name and r["sets"] != "train and strict external"]
    check(f"{name}: no project name, commit, identical code or near duplicate crosses train, validation and test", all(r["shared_normalized_project_names"] + r["shared_commits"] + r["identical_normalized_codes"] + r["near_duplicate_pairs"] == 0 for r in part))
for name in ["historical", "controlled", "confirmation", "single_label"]:
    p = protocols.Protocol(name)
    check(f"{name}: training and evaluation rows have different identifiers", not protocols.check_disjoint(p))
    ok = all(len(p.split(f, s)[0]) > 0 for f in protocols.LABEL_FRACTIONS for s in protocols.SEEDS)
    check(f"{name}: all 15 label budgets rebuild from the manifest", ok)
    nested = all(set(p.split(0.05, s)[0].row_id) <= set(p.split(0.10, s)[0].row_id) <= set(p.split(0.25, s)[0].row_id) for s in protocols.SEEDS)
    check(f"{name}: label budgets are nested", nested)
    check(f"{name}: every class has at least one labeled function in every budget", all(p.split(f, s)[0].label.nunique() == len(p.classes) for f in protocols.LABEL_FRACTIONS for s in protocols.SEEDS))

a = pd.read_csv(OUT / "historical" / "label_budgets.csv.gz").set_index("row_id")
b = pd.read_csv(OUT / "controlled" / "label_budgets.csv.gz").set_index("row_id")
both = a.index.intersection(b.index)
overlap_budgets = []
for column in a.columns:
    x, y = a.loc[both, column] == "labeled", b.loc[both, column] == "labeled"
    overlap_budgets.append({"budget": column, "labeled_historical": int((a[column] == "labeled").sum()), "labeled_controlled": int((b[column] == "labeled").sum()), "labeled_in_both": int((x & y).sum())})

pd.DataFrame(summary).to_csv(RESULTS / "protocol_summary.csv", index=False)
pd.DataFrame(budget_rows).to_csv(RESULTS / "protocol_label_budgets.csv", index=False)
pd.DataFrame(overlap_rows).to_csv(RESULTS / "protocol_overlap_checks.csv", index=False)
pd.DataFrame(overlap_budgets).to_csv(RESULTS / "historical_vs_controlled_labeled_rows.csv", index=False)
pd.DataFrame(checks).to_csv(RESULTS / "protocol_checks.csv", index=False)
print(pd.DataFrame(summary).drop(columns=["description"]).to_string(index=False))
print(pd.DataFrame(overlap_rows).to_string(index=False))
print(f"checks passed: {sum(c['passed'] for c in checks)} of {len(checks)}")
sys.exit(0 if all(c["passed"] for c in checks) else 1)
