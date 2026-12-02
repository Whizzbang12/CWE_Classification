"""Fixed rules for near duplicates and for unseen-project evaluation.

All numbers here were chosen before any near-duplicate result or model score of this work existed. Do not tune them on test results.
"""

import pandas as pd

import common
from similarity import Groups

CONFIG = {
    "shingle_tokens": 5,
    "reported_thresholds": [0.80, 0.90, 0.95],
    # 0.80 is the most cautious of the three: it removes the most possible copies from validation and test.
    "filter_threshold": 0.80,
    # Very short functions look alike by chance. Below this number of code tokens only identical code counts.
    "min_tokens_for_near": 30,
    "priority": ["train", "val", "test"],
    "exhaustive_check_queries": 2000,
    "exhaustive_check_seed": 0,
}

# Repository or project names that say nothing about which software it is. An equal generic name is only an uncertain link.
GENERIC_NAMES = {"src", "core", "source", "platform", "code", "main", "master"}


def load_near_pairs(threshold=CONFIG["filter_threshold"]):
    pairs = pd.read_csv(common.DQ / "near_duplicate_pairs.csv.gz", usecols=["norm_id_a", "norm_id_b", "similarity"])
    return pairs[pairs.similarity >= threshold - 1e-9]


def duplicate_groups(norm_ids, pairs):
    """Group id for each norm_id. Identical normalized code is one id already; near pairs join ids."""
    wanted = set(norm_ids)
    groups = Groups()
    for a, b in pairs[["norm_id_a", "norm_id_b"]].itertuples(index=False):
        if a in wanted and b in wanted:
            groups.join(a, b)
    return {n: groups.find(n) for n in wanted}


def apply_duplicate_policy(table, pairs, split_column="split"):
    """Decide which functions to keep, so that no duplicate group crosses train, validation and test.

    No function changes its split, so project separation stays as it was. Rule for each group:
    0. A project written in two ways (for example "GIMP" and "gimp") is one project: if it has training functions, drop its validation and test functions; else, if it has validation functions, drop its test functions.
    1. If the group has a training function, drop its validation and test functions.
    2. Else, if it has a validation function, drop its test functions.
    3. Inside one split, keep one of each set of identical (normalized) functions: the first row of the source dataset. Near duplicates inside one split stay.
    The rule looks at code only, never at labels.
    """
    out = table[["row_id", "code_id", "norm_id", "project", "commit_id", "cwe_label", split_column]].copy()
    group_of = duplicate_groups(out.norm_id, pairs)
    out["duplicate_group"] = out.norm_id.map(group_of)
    rank = {name: i for i, name in enumerate(CONFIG["priority"])}
    part = out[split_column].map(rank)
    best = part.groupby(out.duplicate_group).transform("min")
    out["keep"] = True
    out["reason"] = ""
    project_best = part.groupby(out.project.map(common.normalize_project)).transform("min")
    variant = part > project_best
    out.loc[variant, "keep"] = False
    out.loc[variant, "reason"] = "same project under another spelling in " + project_best[variant].map(dict(enumerate(CONFIG["priority"])))
    crossing = (part > best) & out.keep
    out.loc[crossing, "keep"] = False
    out.loc[crossing, "reason"] = "duplicate of a function in " + best[crossing].map(dict(enumerate(CONFIG["priority"])))
    order = out.row_id.str.split("-").str[1].astype(int)
    first = out.assign(order=order).sort_values("order").duplicated([split_column, "norm_id"]).reindex(out.index)
    again = first & out.keep
    out.loc[again, "keep"] = False
    out.loc[again, "reason"] = "identical code already kept in the same split"
    return out


# ---------------------------------------------------------------- external evaluation sets

def original_external_set(name, diversevul_space_ids, kept_classes):
    """The BigVul or MegaVul cleaning of analysis.ipynb (cell 'rq3'), with the count after each step."""
    frame = common.vulnerable(name)
    frame["cwes"] = frame.cwes.map(lambda cwes: [c for c in cwes if c.startswith("CWE-") and c[4:].isdigit()])
    counts = {"vulnerable rows": len(frame)}
    frame = frame[(frame.cwes.map(len) > 0) & (frame.func.str.strip() != "")].copy()
    counts["with a valid CWE and code"] = len(frame)
    frequency = frame.cwes.explode().value_counts()
    frame["cwe_label"] = frame.cwes.map(lambda c: common.pick_label(c, frequency))
    frame = frame.drop_duplicates("space_id")
    counts["after removing copies inside the dataset"] = len(frame)
    frame = frame[~frame.space_id.isin(diversevul_space_ids)]
    counts["after removing copies of DiverseVul functions"] = len(frame)
    frame = frame[frame.cwe_label.isin(kept_classes)].reset_index(drop=True)
    counts["after keeping the 82 classes"] = len(frame)
    return frame, counts


def project_matches(diversevul_labeled, external):
    """Link external projects to DiverseVul projects, with the evidence for each link.

    The unit on the external side is (project name, repository name from the commit link), because names such as "Android" or "savannah" stand for many repositories.
    Confirmed: the normalized project names are equal, or the unit and the DiverseVul project contain the same commit hash (a commit hash identifies one change; forks share them).
    Uncertain: only the repository name or a very loose form of the name is equal, or the equal name is generic.
    """
    dv = diversevul_labeled[["project", "commit_id"]].drop_duplicates()
    by_normal, by_loose = {}, {}
    for project in dv.project.unique():
        by_normal.setdefault(common.normalize_project(project), set()).add(project)
        by_loose.setdefault(common.loose_project(project), set()).add(project)
    commit_projects = dv[dv.commit_id.str.len() >= 12].groupby("commit_id").project.agg(set).to_dict()

    rows = []
    external = external.assign(target_repository=external.repo_url.map(common.repository_name))
    for (dataset, project, repo), part in external.groupby(["dataset", "project", "target_repository"]):
        evidence, weak = {}, {}
        name = common.normalize_project(project)
        for dv_project in by_normal.get(name, ()):
            if name in GENERIC_NAMES:
                weak.setdefault(dv_project, "equal generic name")
            else:
                evidence.setdefault(dv_project, []).append("same raw name" if dv_project == project else "same normalized name")
        shared = {}
        for commit in set(part.commit_id):
            for dv_project in commit_projects.get(commit, ()):
                shared[dv_project] = shared.get(dv_project, 0) + 1
        for dv_project, n in shared.items():
            evidence.setdefault(dv_project, []).append(f"{n} shared commits")
        if repo and repo not in GENERIC_NAMES:
            for dv_project in by_normal.get(repo, ()):
                weak.setdefault(dv_project, "repository name in link")
        loose = common.loose_project(project)
        if loose not in GENERIC_NAMES:
            for dv_project in by_loose.get(loose, ()):
                weak.setdefault(dv_project, "similar name")
        key = {"dataset": dataset, "target_project": project, "target_repository": repo}
        rows += [{**key, "diversevul_project": p, "status": "confirmed", "evidence": "; ".join(how)} for p, how in evidence.items()]
        rows += [{**key, "diversevul_project": p, "status": "uncertain", "evidence": how} for p, how in sorted(weak.items()) if p not in evidence]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- flags
def flag_external(external, matches, split_of_project, diversevul_all, pairs):
    """Add one True/False column per overlap reason to the external functions. `diversevul_all` holds all vulnerable DiverseVul functions."""
    out = external.copy()
    out["target_repository"] = out.repo_url.map(common.repository_name)
    matches = matches.fillna({"target_repository": ""})
    dv = diversevul_all.assign(split=diversevul_all.project.map(split_of_project))

    def seen(status, splits):
        link = matches[(matches.status == status) & matches.diversevul_project.map(split_of_project).isin(splits)]
        keys = set(zip(link.dataset, link.target_project, link.target_repository))
        return pd.Series([k in keys for k in zip(out.dataset, out.project, out.target_repository)], index=out.index)

    out["project_in_train"] = seen("confirmed", ["train"])
    out["project_in_val"] = seen("confirmed", ["val"])
    out["uncertain_project_in_train_or_val"] = seen("uncertain", ["train", "val"])
    used = dv[dv.split.isin(["train", "val"])]
    out["commit_in_train_or_val"] = out.commit_id.isin(set(used.commit_id) - {""})
    out["identical_code_in_train_or_val"] = out.norm_id.isin(set(used.norm_id))
    used_ids = set(used.norm_id)
    partners = set(pairs.norm_id_a[pairs.norm_id_b.isin(used_ids)]) | set(pairs.norm_id_b[pairs.norm_id_a.isin(used_ids)])
    out["near_duplicate_in_train_or_val"] = out.norm_id.isin(partners)

    out["set_original"] = True
    out["set_unseen_in_training"] = ~out.project_in_train
    out["set_unseen_in_training_and_validation"] = ~(out.project_in_train | out.project_in_val)
    out["set_strict"] = out.set_unseen_in_training_and_validation & ~(out.uncertain_project_in_train_or_val | out.commit_in_train_or_val | out.identical_code_in_train_or_val | out.near_duplicate_in_train_or_val)
    return out


SUBSETS = ["set_original", "set_unseen_in_training", "set_unseen_in_training_and_validation", "set_strict"]
FLAGS = ["project_in_train", "project_in_val", "uncertain_project_in_train_or_val", "commit_in_train_or_val", "identical_code_in_train_or_val", "near_duplicate_in_train_or_val"]


def subset_summary(flagged, rare_classes):
    rows = []
    for dataset, part in flagged.groupby("dataset"):
        for subset in SUBSETS:
            s = part[part[subset]]
            rare = s.cwe_label.isin(rare_classes)
            rows.append({"dataset": dataset, "subset": subset.removeprefix("set_"), "functions": len(s), "removed_from_original": len(part) - len(s), "projects": s.project.nunique(), "classes": s.cwe_label.nunique(), "rare_classes": s.cwe_label[rare].nunique(), "common_classes": s.cwe_label[~rare].nunique(), "rare_functions": int(rare.sum()), "common_functions": int((~rare).sum())})
    return pd.DataFrame(rows)
