"""Read-only checks of the data split. They change nothing. Run from the project root: python src/reproducibility/check_data_splits.py"""

import nbformat
import pandas as pd

nb = nbformat.read("src/notebooks/diagnostics/diagnosis.ipynb", as_version=4)
ns = {}
for cell in nb.cells:
    if cell.cell_type == "code" and any(key in cell.source for key in ["from pathlib import Path", 'OUT_DIR = RESULTS_DIR / "diagnosis"', "MIN_COUNT = 2", "SPLIT_SEED = 1060"]):
        exec(cell.source, ns)

splits, rare = ns["splits"], ns["rare_classes"]
train, val, test = splits["train"], splits["val"], splits["test"]


def squash(series):
    return series.map(lambda code: "".join(str(code).split()))


print("\n== Leakage checks")
for name, other in [("val", val), ("test", test)]:
    print(f"{name}: projects shared with train {len(set(train.project) & set(other.project))} | commit ids shared with train {len(set(train.commit_id) & set(other.commit_id))} | exact code copies {other.func.isin(set(train.func)).sum()} | copies ignoring spaces {squash(other.func).isin(set(squash(train.func))).sum()}")
print("val and test share projects:", len(set(val.project) & set(test.project)))

print("\n== Classes")
print("train classes:", train.cwe_label.nunique(), "| missing in val:", train.cwe_label.nunique() - val.cwe_label.nunique(), "| missing in test:", train.cwe_label.nunique() - test.cwe_label.nunique())
for name, df in splits.items():
    counts = df.cwe_label.value_counts()
    part = counts[counts.index.isin(rare)]
    print(f"{name}: rare classes present {len(part)} | rare rows {part.sum()} | rare classes with 1-2 rows {(part <= 2).sum()}")

print("\n== Commits per rare class")
commits = train[train.cwe_label.isin(rare)].groupby("cwe_label").commit_id.nunique()
print("train: median commits per rare class", commits.median(), "| classes with 1-2 commits", int((commits <= 2).sum()))
commits = test[test.cwe_label.isin(rare)].groupby("cwe_label").commit_id.nunique()
print("test: rare classes from one commit", int((commits == 1).sum()), "of", len(commits))

print("\n== Labels")
vulnerable = ns["labeled"]
print("rows with more than one CWE:", int((vulnerable.cwe.map(len) > 1).sum()), "of", len(vulnerable))
print("rows labeled with a pillar or category style id (CWE-264, 399, 310, 189, 255, 254, 664, 707):", int(vulnerable.cwe_label.isin([f"CWE-{i}" for i in (264, 399, 310, 189, 255, 254, 664, 707)]).sum()))
