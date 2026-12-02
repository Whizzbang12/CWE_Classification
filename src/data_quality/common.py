"""Shared paths, dataset loaders, identifiers and project-name rules for the data quality and experimental design work.

Raw code is cached outside the repository only. Files written into results/ hold identifiers, labels and numbers, never code.

Identifiers:
- row_id: one row of one source dataset. dv-<row in the pinned DiverseVul parquet files>, bv-<row number column of MSR_data_cleaned.csv>, mv-<position in megavul_simple.json>.
- code_id: first 16 characters of the SHA-256 of the raw code. Same raw code gives the same code_id.
- norm_id: the same for the normalized token text (comments and formatting removed).
"""

import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import code_tokens

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DQ = RESULTS / "data_quality"
DESIGN = RESULTS / "experimental_design"
DQ_FIG = ROOT / "figures" / "data_quality"
DESIGN_FIG = ROOT / "figures" / "experimental_design"
LOCAL = Path(os.environ.get("PROJECT_LOCAL_DIR", ROOT / "local"))
CACHE = LOCAL / "investigations" / "cache"
AUDIT = LOCAL / "investigations" / "label_audit"
TAXONOMY_DIR = LOCAL / "investigations" / "cwe_taxonomy"
LOGS = LOCAL / "logs" / "data_quality"
DATA = Path(os.environ.get("PROJECT_DATA_DIR", ROOT / "Data"))
for folder in (DQ, DESIGN, DQ_FIG, DESIGN_FIG, CACHE, AUDIT, LOGS):
    folder.mkdir(parents=True, exist_ok=True)

DIVERSEVUL_REPO = "claudios/DiverseVul"
DIVERSEVUL_REVISION = "98c294b3caaa94170e77282f1587ea20c3d59784"
SPLIT_SEED = 1060
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
MIN_COUNT, MIN_TRAIN, RARE_MAX = 2, 10, 50
LABEL_FRACS, LABEL_SEEDS = [0.05, 0.10, 0.25], [0, 1, 2, 3, 4]


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {message}"
    print(line, flush=True)
    with open(LOGS / "progress.log", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def short_hash(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def save(frame, path, **kwargs):
    """Write a result table. A table with a code column is refused."""
    assert not {"func", "code", "message", "func_before"} & set(frame.columns), f"{path.name}: raw text must stay outside the repository"
    frame.to_csv(path, index=False, **kwargs)
    return frame


# ---------------------------------------------------------------- loaders

def load_diversevul():
    """All rows of the pinned DiverseVul revision, in the same order as the experiment notebooks."""
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(DIVERSEVUL_REPO, repo_type="dataset", revision=DIVERSEVUL_REVISION))
    frame = pd.concat(pd.read_parquet(path) for path in sorted(folder.glob("data/*.parquet"))).reset_index(drop=True)
    frame["cwe"] = frame["cwe"].map(list)
    return frame


def iter_diversevul():
    frame = load_diversevul()
    for i, (func, target, cwes, project, commit, message) in enumerate(zip(frame.func, frame.target, frame.cwe, frame.project, frame.commit_id, frame.message)):
        yield {"row_id": f"dv-{i}", "func": func, "is_vul": int(target) == 1, "cwes": list(cwes), "project": project, "commit_id": commit, "repo_url": "", "message": message}


def iter_bigvul():
    csv.field_size_limit(2**31 - 1)
    with open(DATA / "BigVul" / "MSR_data_cleaned.csv", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            yield {"row_id": f"bv-{row['']}", "func": row["func_before"], "is_vul": row["vul"] == "1", "cwes": [row["CWE ID"]] if row["CWE ID"] else [], "project": row["project"], "commit_id": row["commit_id"], "repo_url": row["codeLink"], "message": row["commit_message"]}


def iter_json_array(path, chunk=1 << 24):
    """Read a large JSON array one object at a time, so that the whole file is never in memory."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as handle:
        buffer, position = handle.read(chunk), 0
        position = buffer.index("[") + 1
        while True:
            while position < len(buffer) and buffer[position] in ", \n\r\t":
                position += 1
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                value, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                more = handle.read(chunk)
                if not more:
                    raise
                buffer, position = buffer[position:] + more, 0
                continue
            yield value


def iter_megavul():
    for i, row in enumerate(iter_json_array(DATA / "MegaVul" / "megavul_simple.json")):
        vulnerable = bool(row["is_vul"])
        # A vulnerable row is the version before the fix. A safe row has its code in "func".
        func = (row.get("func_before") if vulnerable else row.get("func") or row.get("func_before")) or ""
        yield {"row_id": f"mv-{i}", "func": func, "is_vul": vulnerable, "cwes": list(row.get("cwe_ids") or []), "project": row["repo_name"], "commit_id": row.get("commit_hash") or "", "repo_url": row.get("git_url") or "", "message": row.get("commit_msg") or ""}


SOURCES = {"diversevul": iter_diversevul, "bigvul": iter_bigvul, "megavul": iter_megavul}


def build_cache():
    """One pass over each raw dataset. Saves hashes of every function, and the full text of vulnerable functions (outside the repository)."""
    for name, source in SOURCES.items():
        hash_path, vul_path = CACHE / f"{name}_all_hashes.parquet", CACHE / f"{name}_vulnerable.parquet"
        if hash_path.exists() and vul_path.exists():
            log(f"cache {name}: already built")
            continue
        log(f"cache {name}: reading")
        hashes, vulnerable = [], []
        for count, row in enumerate(source(), 1):
            func = str(row["func"] or "")
            tokens = code_tokens.tokenize(func)
            record = {"row_id": row["row_id"], "is_vul": row["is_vul"], "code_id": short_hash(func), "space_id": short_hash("".join(func.split())), "norm_id": short_hash(" ".join(tokens)), "n_code_tokens": len(tokens)}
            hashes.append(record)
            if row["is_vul"]:
                vulnerable.append({**record, "func": func, "cwes": row["cwes"], "project": str(row["project"]), "commit_id": str(row["commit_id"]), "repo_url": str(row["repo_url"]), "message": str(row["message"])})
            if count % 50000 == 0:
                log(f"cache {name}: {count} rows")
        pd.DataFrame(hashes).to_parquet(hash_path)
        pd.DataFrame(vulnerable).to_parquet(vul_path)
        log(f"cache {name}: done, {len(hashes)} rows, {len(vulnerable)} vulnerable")


def vulnerable(name, columns=None):
    frame = pd.read_parquet(CACHE / f"{name}_vulnerable.parquet", columns=columns)
    if "cwes" in frame:
        frame["cwes"] = frame["cwes"].map(list)
    return frame


def all_hashes(name):
    return pd.read_parquet(CACHE / f"{name}_all_hashes.parquet")


# ---------------------------------------------------------------- experiment data

def pick_label(cwes, frequency, rarest=True):
    """One label from a list. Ties go to the label that comes first in the list."""
    sign = 1 if rarest else -1
    return min(cwes, key=lambda c: (sign * frequency.get(c, 0), cwes.index(c)))


def labeled_diversevul():
    """Vulnerable DiverseVul functions with code and at least one CWE (before any class filter)."""
    frame = vulnerable("diversevul")
    return frame[(frame.cwes.map(len) > 0) & (frame.func.str.strip() != "")].reset_index(drop=True)


def project_assignment(projects, seed):
    """The split rule of analysis.ipynb: shuffle the sorted project names, then take 70% / 15% / rest."""
    names = pd.Series(projects).drop_duplicates().sort_values().to_numpy()
    order = np.random.RandomState(seed).permutation(len(names))
    n_train, n_val = int(TRAIN_FRAC * len(names)), int(VAL_FRAC * len(names))
    split = pd.Series("test", index=names)
    split.iloc[order[:n_train]] = "train"
    split.iloc[order[n_train:n_train + n_val]] = "val"
    return split


def experiment_table():
    """The 16,098 labeled functions of the experiment with their label and split (seed 1060)."""
    data = labeled_diversevul()
    frequency = data.cwes.explode().value_counts()
    data["cwe_label"] = data.cwes.map(lambda c: pick_label(c, frequency))
    counts = data.cwe_label.value_counts()
    data = data[data.cwe_label.isin(counts[counts >= MIN_COUNT].index)].reset_index(drop=True)
    data["split"] = data.project.map(project_assignment(data.project, SPLIT_SEED))
    return data


def eligible(data, column="cwe_label", split_column="split"):
    """Keep classes with at least 10 training functions. Returns the table, the training counts and the rare classes."""
    counts = data.loc[data[split_column] == "train", column].value_counts()
    kept = counts[counts >= MIN_TRAIN]
    table = data[data[column].isin(kept.index)].reset_index(drop=True)
    return table, kept, set(kept[kept < RARE_MAX].index)


def label_budget_membership(train, train_counts, frac, seed):
    """True for the labeled functions. Same rule as make_label_split in analysis.ipynb."""
    shuffled = train.sample(frac=1, random_state=seed)
    wanted = shuffled["cwe_label"].map(lambda label: max(1, int(frac * train_counts[label] + 0.5)))
    labeled = shuffled.groupby("cwe_label").cumcount() < wanted
    return labeled.reindex(train.index)


# ---------------------------------------------------------------- projects

def normalize_project(name):
    """Lower case, without '.git' and without signs. 'PHP-src' and 'php_src' become the same name."""
    name = str(name).lower().strip()
    name = name[:-4] if name.endswith(".git") else name
    return re.sub(r"[^a-z0-9]", "", name)


def repository_name(url):
    """The repository name inside a commit link, if the link has a known form."""
    url = str(url)
    for pattern in (r"github\.com/[^/]+/([^/]+)/", r"[?&]p=([^;&]+?)(?:\.git)?[;&]", r"/cgit/(?:[^/]+/)*([^/]+?)(?:\.git)?/commit", r"gitlab[^/]*/[^/]+/([^/]+)/", r"googlesource\.com/(?:[^+]+/)*([^/+]+)/\+", r"/([^/]+?)\.git/commit"):
        match = re.search(pattern, url)
        if match:
            return normalize_project(match.group(1))
    return ""


def loose_project(name):
    """A very loose form, used only to list uncertain matches."""
    name = normalize_project(name)
    name = re.sub(r"^lib(?=[a-z]{3,})", "", name)
    return re.sub(r"(?<=[a-z]{3})(src|source|core|ng|legacy|[0-9]+)$", "", name)
