"""Build the pool of non-vulnerable DiverseVul functions for semi-supervised learning (adviser item B4).

  python src/data_preparation/build_nonvulnerable_pool.py [--protocol controlled]

Only functions from training projects stay. Functions that could leak validation, test or external evaluation code are removed with the same duplicate rules as before. No CWE label is given to any pool function.
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_quality"))
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
from scipy import sparse

import code_tokens
import common
import policy
import similarity
from training import paths, protocols

parser = argparse.ArgumentParser()
parser.add_argument("--protocol", default="controlled")
parser.add_argument("--check-queries", type=int, default=500)
args = parser.parse_args()
started = time.time()
protocol = protocols.Protocol(args.protocol)
THRESHOLD = policy.CONFIG["filter_threshold"]
MIN_TOKENS = policy.CONFIG["min_tokens_for_near"]


def say(message):
    print(f"[{time.time() - started:6.0f} s] {message}", flush=True)


frame = common.load_diversevul()
hashes = common.all_hashes("diversevul")
assert list(hashes.row_id) == [f"dv-{i}" for i in range(len(frame))], "cache and dataset rows differ"
table = hashes.assign(project=frame.project.astype(str), commit_id=frame.commit_id.astype(str))
table["name"] = table.project.map(common.normalize_project)

split_of = pd.read_csv(common.RESULTS / "project_split.csv").set_index("project").split
if args.protocol == "confirmation":
    split_of = pd.read_csv(common.DESIGN / "second_split_projects.csv").set_index("project").split
# A project written in two ways counts as evaluation if any spelling is in validation or test.
names = pd.DataFrame({"name": split_of.index.map(common.normalize_project), "split": split_of.to_numpy()})
evaluation_names = set(names.name[names.split.isin(["val", "test"])])
training_names = set(names.name[names.split == "train"]) - evaluation_names

steps = []
pool = table[~table.is_vul]


def keep(mask, reason):
    global pool
    steps.append({"step": reason, "removed": int((~mask).sum()), "remaining": int(mask.sum())})
    pool = pool[mask]
    say(f"{reason}: removed {steps[-1]['removed']}, remaining {steps[-1]['remaining']}")


steps.append({"step": "all non-vulnerable rows", "removed": 0, "remaining": len(pool)})
bad = (pool.n_code_tokens == 0) | pool.project.isin(["", "nan", "None"]) | ~pool.commit_id.str.fullmatch(r"[0-9a-fA-F]{12,}")
keep(~bad, "empty code, missing project or missing commit identifier")
keep(pool.name.isin(training_names), "project not only in training")
evaluation_commits = set(table.commit_id[table.name.isin(evaluation_names)])
keep(~pool.commit_id.isin(evaluation_commits), "commit also in a validation or test project")

vulnerable_rows = table[table.is_vul]
keep(~pool.norm_id.isin(set(vulnerable_rows.norm_id)), "same normalized code as a vulnerable function")

external_rows = protocol.role("external")
index = pd.read_csv(common.DQ / "vulnerable_function_index.csv", keep_default_na=False)
external_index = index[index.row_id.isin(set(external_rows.row_id))]
assert len(external_index) == len(external_rows)
keep(~pool.norm_id.isin(set(external_index.norm_id)), "same normalized code as an external evaluation function")
keep(~pool.norm_id.duplicated(), "identical normalized code already in the pool")

# ---------------------------------------------------------------- near duplicates between the pool and evaluation code
say("reading code of the comparison functions")
codes = {}
for name in ["diversevul", "bigvul", "megavul"]:
    part = common.vulnerable(name, columns=["row_id", "norm_id", "func", "n_code_tokens"])
    codes[name] = part
dv_vul = codes["diversevul"].merge(vulnerable_rows[["row_id", "name"]], on="row_id")
evaluation_targets = pd.concat([
    dv_vul[dv_vul["name"].isin(evaluation_names)][["norm_id", "func", "n_code_tokens"]].assign(kind="evaluation"),
    pd.concat([codes["bigvul"], codes["megavul"]]).set_index("row_id").loc[external_rows.row_id][["norm_id", "func", "n_code_tokens"]].assign(kind="evaluation"),
    dv_vul[dv_vul["name"].isin(training_names)][["norm_id", "func", "n_code_tokens"]].assign(kind="training"),
])
targets = evaluation_targets[evaluation_targets.n_code_tokens >= MIN_TOKENS].drop_duplicates(["norm_id", "kind"]).reset_index(drop=True)
long_enough = pool[pool.n_code_tokens >= MIN_TOKENS]
pool_positions = long_enough.row_id.str.split("-").str[1].astype(int).to_numpy()
say(f"shingles for {len(targets)} comparison and {len(long_enough)} pool functions")


def token_lists():
    for func in targets.func:
        yield code_tokens.tokenize(func)
    functions = frame.func
    for count, position in enumerate(pool_positions, 1):
        if count % 50000 == 0:
            say(f"tokenized {count} pool functions")
        yield code_tokens.tokenize(str(functions.iat[position]))


del codes, dv_vul, evaluation_targets
sets = code_tokens.shingle_sets(token_lists())
say("ranking shingles")
ranked, n_shingles = similarity.to_ranks(sets)
del sets
target_sets, pool_sets = ranked[:len(targets)], ranked[len(targets):]


def prefix(x):
    return x[:len(x) - int(np.ceil(THRESHOLD * len(x) - 1e-9)) + 1].tolist()


inverted = defaultdict(list)
for i, x in enumerate(target_sets):
    for token in prefix(x):
        inverted[token].append(i)
sizes = np.array([len(x) for x in target_sets])
kinds = targets.kind.to_numpy()
hit_evaluation = np.zeros(len(pool_sets), dtype=bool)
hit_training = np.zeros(len(pool_sets), dtype=bool)
say("searching")
for p, x in enumerate(pool_sets):
    candidates = set()
    for token in prefix(x):
        candidates.update(inverted.get(token, ()))
    size = len(x)
    for t in candidates:
        evaluation = kinds[t] == "evaluation"
        if (hit_evaluation[p] if evaluation else hit_training[p]) or not THRESHOLD * size - 1e-9 <= sizes[t] <= size / THRESHOLD + 1e-9:
            continue
        shared = np.intersect1d(x, target_sets[t], assume_unique=True).size
        if shared / (size + sizes[t] - shared) >= THRESHOLD - 1e-12:
            if evaluation:
                hit_evaluation[p] = True
            else:
                hit_training[p] = True
    if p % 50000 == 0 and p:
        say(f"searched {p}")

# Check the filtered search against a comparison with every target.
say("exhaustive check")
rng = np.random.RandomState(0)
found = np.flatnonzero(hit_evaluation)
queries = np.unique(np.concatenate([rng.choice(len(pool_sets), args.check_queries, replace=False), found[:args.check_queries // 5]]))


def matrix(parts):
    lengths = np.array([len(s) for s in parts])
    indices = np.concatenate(parts)
    return sparse.csr_matrix((np.ones(len(indices), dtype=np.int32), indices, np.concatenate([[0], np.cumsum(lengths)])), shape=(len(parts), n_shingles)), lengths


evaluation_positions = np.flatnonzero(kinds == "evaluation")
target_matrix, target_lengths = matrix([target_sets[i] for i in evaluation_positions])
query_matrix, query_lengths = matrix([pool_sets[i] for i in queries])
shared = (query_matrix @ target_matrix.T).tocoo()
score = shared.data / (query_lengths[shared.row] + target_lengths[shared.col] - shared.data)
truth = np.zeros(len(queries), dtype=bool)
truth[shared.row[score >= THRESHOLD - 1e-12]] = True
disagreements = int((truth != hit_evaluation[queries]).sum())
say(f"exhaustive check: {len(queries)} functions, {int(truth.sum())} with a match, {disagreements} disagreements")
assert disagreements == 0

near_eval = set(long_enough.row_id[hit_evaluation])
near_train = set(long_enough.row_id[hit_training])
keep(~pool.row_id.isin(near_eval), "near duplicate (0.80) of a validation, test or external evaluation function")

pool = pool.sort_values("row_id", key=lambda s: s.str.split("-").str[1].astype(int)).reset_index(drop=True)
pool["near_duplicate_of_vulnerable_training"] = pool.row_id.isin(near_train)
out = pool[["row_id", "code_id", "norm_id", "project", "commit_id", "n_code_tokens", "near_duplicate_of_vulnerable_training"]]
folder = paths.POOL / args.protocol
folder.mkdir(parents=True, exist_ok=True)
common.save(out, folder / "pool.csv.gz", compression={"method": "gzip", "mtime": 0})

# ---------------------------------------------------------------- checks and statistics
train, val, test = protocol.role("train"), protocol.role("val"), protocol.role("test")
by_id = table.set_index("row_id")
evaluation_ids = list(val.row_id) + list(test.row_id)
checks = {
    "no vulnerable row": int(by_id.loc[out.row_id].is_vul.sum()),
    "no validation or test project": int(out.project.map(common.normalize_project).isin(evaluation_names).sum()),
    "no commit of a validation or test function": int(out.commit_id.isin(set(by_id.loc[evaluation_ids].commit_id)).sum()),
    "no normalized code of a validation or test function": int(out.norm_id.isin(set(by_id.loc[evaluation_ids].norm_id)).sum()),
    "no normalized code of an external evaluation function": int(out.norm_id.isin(set(external_index.norm_id)).sum()),
    "unique row identifiers": int(out.row_id.duplicated().sum()),
    "no shared row with the labeled training data": int(out.row_id.isin(set(train.row_id)).sum()),
}
assert not any(checks.values()), checks

ratios = []
labeled_budgets = pd.read_csv(protocol.folder / "label_budgets.csv.gz")
for column in labeled_budgets.columns[1:]:
    unlabeled = int((labeled_budgets[column] == "unlabeled").sum())
    ratios.append(len(out) / unlabeled)
meta = {
    "protocol": args.protocol,
    "protocol_fingerprint": protocol.meta["fingerprint"],
    "functions": len(out),
    "projects": int(out.project.nunique()),
    "commits": int(out.commit_id.nunique()),
    "functions_under_30_tokens": int((out.n_code_tokens < MIN_TOKENS).sum()),
    "near_duplicate_of_vulnerable_training_kept_and_flagged": int(out.near_duplicate_of_vulnerable_training.sum()),
    "nonvulnerable_per_vulnerable_unlabeled": {"min": round(min(ratios), 1), "max": round(max(ratios), 1)},
    "median_code_tokens": float(out.n_code_tokens.median()),
    "share_over_510_code_tokens": round(float((out.n_code_tokens > 510).mean()), 4),
    "largest_project_share": round(float(out.project.value_counts(normalize=True).iloc[0]), 4),
    "exhaustive_check": {"functions": int(len(queries)), "disagreements": disagreements},
    "checks_violations": checks,
    "fingerprint": paths.short_hash("\n".join(out.row_id + "|" + out.code_id)),
}
paths.write_json(folder / "meta.json", meta)
pd.DataFrame(steps).to_csv(folder / "filter_steps.csv", index=False)
out.project.value_counts().rename_axis("project").rename("functions").head(30).to_csv(folder / "largest_projects.csv")
say(f"done: {len(out)} functions")
print(pd.DataFrame(steps).to_string(index=False))
print({k: v for k, v in meta.items() if k != "checks_violations"})
