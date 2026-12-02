"""Readable tables of the controlled experiments, built only from the CSV files of the other scripts.

  python src/result_analysis/make_tables.py
Output: results/controlled_experiments/tables.md
"""

import pandas as pd

import common

BUDGETS = [(0.05, "5%"), (0.10, "10%"), (0.25, "25%")]
NAMES = {"sup": "Short supervised", "long": "Step-matched supervised", "ssl": "SSL standard", "sslclass": "SSL class-aware", "ssllong": "SSL long teacher",
         "sslpool": "SSL mixed pool", "moevdrouter": "MoEVD router (adapted)", "fullsup": "All labels", "llmzero": "Qwen zero-shot", "llmfew": "Qwen 5-shot"}


def markdown(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def load():
    scores = pd.read_csv(common.OUTPUT / "scores_mean_sd.csv")
    scores.loc[scores.label_fraction > 1, "label_fraction"] /= 100
    boot = pd.read_csv(common.OUTPUT / "paired_bootstrap.csv", dtype={"label_percent": str})
    return scores, boot


def cell(scores, protocol, encoder, method, fraction, evaluation="test", metric="macro_f1", level="fine", checkpoint="full_validation"):
    part = scores[(scores.protocol == protocol) & (scores.encoder == encoder) & (scores.method == method) & (scores.label_fraction.round(2) == fraction)
                  & (scores.evaluation_set == evaluation) & (scores.level == level) & (scores.checkpoint == checkpoint)]
    if part.empty or pd.isna(part[f"{metric}_mean"].iloc[0]):
        return "-"
    mean, spread = part[f"{metric}_mean"].iloc[0], part[f"{metric}_std"].iloc[0]
    return f"{mean:.3f}" if pd.isna(spread) else f"{mean:.3f} ± {spread:.3f}"


def interval(boot, metric, protocol="controlled", encoder="codebert", a="ssl", b="long", percent="mean of budgets", evaluation="eval_test", level="fine", checkpoint="full_validation"):
    part = boot[(boot.protocol == protocol) & (boot.encoder == encoder) & (boot.a == a) & (boot.b == b) & (boot.label_percent == percent) & (boot.metric == metric)
                & (boot.evaluation_set == evaluation) & (boot.level == level) & (boot.checkpoint == checkpoint)]
    if part.empty:
        return "-"
    r = part.iloc[0]
    return f"{r.difference:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]"


def method_table(scores, title, protocol, encoder, methods, evaluation="test", level="fine", metrics=("macro_f1", "rare_f1", "common_f1"), checkpoint="full_validation"):
    rows = []
    for method in methods:
        budgets = [(1.0, "all")] if method == "fullsup" else BUDGETS
        for fraction, label in budgets:
            rows.append([NAMES[method], label] + [cell(scores, protocol, encoder, method, fraction, evaluation, m, level, checkpoint) for m in metrics])
    return f"### {title}\n\n" + markdown(["Method", "Labels"] + [m.replace("_", " ") for m in metrics], rows)


def main():
    scores, boot = load()
    parts = ["# Result tables (controlled experiments)", "Mean ± sample standard deviation over 5 seeds. A single number is one run. Differences are `a minus b` with 95% paired project bootstrap intervals."]

    parts.append("## RQ1 and RQ2: main split, CodeBERT, test set")
    parts.append(method_table(scores, "All methods", "controlled", "codebert", ["sup", "long", "ssl", "sslclass", "ssllong", "sslpool", "fullsup"]))
    rows = [[percent if percent == "mean of budgets" else percent + "%", interval(boot, "macro_f1", percent=percent), interval(boot, "rare_f1", percent=percent), interval(boot, "common_f1", percent=percent)] for percent in ["5", "10", "25", "mean of budgets"]]
    parts.append("### Primary comparison: standard SSL minus step-matched supervised\n\n" + markdown(["Labels", "macro F1", "rare F1", "common F1"], rows))
    rows = []
    for a, b in [("ssl", "sup"), ("long", "sup"), ("sslclass", "long"), ("sslclass", "ssl"), ("ssllong", "long"), ("ssllong", "ssl"), ("sslpool", "long"), ("sslpool", "ssl"), ("moevdrouter", "sup")]:
        rows.append([f"{NAMES[a]} − {NAMES[b]}", interval(boot, "macro_f1", a=a, b=b), interval(boot, "rare_f1", a=a, b=b)])
    parts.append("### Secondary comparisons, mean of the 3 budgets\n\n" + markdown(["a − b", "macro F1", "rare F1"], rows))

    parts.append("## Other models")
    parts.append(method_table(scores, "UniXcoder", "controlled", "unixcoder", ["sup", "long", "ssl", "fullsup"]))
    router = [[NAMES["moevdrouter"], label] + [cell(scores, "controlled", "codebert", "moevdrouter", f, metric=m) for m in ["macro_f1", "rare_f1", "common_f1"]] for f, label in BUDGETS + [(1.0, "all")]]
    llm = [[NAMES[m], label] + [cell(scores, "controlled", "llm", m, f, metric=v) for v in ["macro_f1", "rare_f1", "common_f1"]] for m, f, label in [("llmzero", 1.0, "no training"), ("llmfew", 0.05, "5 examples from the 5% set")]]
    parts.append("### MoEVD router and Qwen2.5-Coder-7B\n\n" + markdown(["Method", "Labels", "macro f1", "rare f1", "common f1"], router + llm))

    parts.append("## Confirmation: second split and other labeling rule")
    parts.append(method_table(scores, "Second split (seed 2026)", "confirmation", "codebert", ["sup", "long", "ssl", "ssllong", "fullsup"]))
    parts.append(method_table(scores, "Single-label rule (functions with exactly one CWE)", "single_label", "codebert", ["sup", "long", "ssl"]))
    rows = [[name, interval(boot, "macro_f1", protocol=p, encoder=e), interval(boot, "rare_f1", protocol=p, encoder=e)] for p, e, name in
            [("controlled", "codebert", "Main split, CodeBERT"), ("controlled", "unixcoder", "Main split, UniXcoder"), ("confirmation", "codebert", "Second split"), ("single_label", "codebert", "Single-label rule")]]
    parts.append("### Standard SSL minus step-matched supervised, mean of budgets\n\n" + markdown(["Setting", "macro F1", "rare F1"], rows))

    parts.append("## Parent-level classes (test set)")
    for level, title in [("pillar", "MITRE pillar level"), ("view_1003", "View 1003 level")]:
        parts.append(method_table(scores, title, "controlled", "codebert", ["sup", "long", "ssl", "ssllong"], level=level, metrics=("macro_f1", "accuracy")))
        parts.append(f"Standard SSL minus step-matched supervised, macro F1, mean of budgets: {interval(boot, 'macro_f1', level=level)}")

    parts.append("## RQ3: external datasets (main split models, no tuning)")
    for source in ["bigvul", "megavul"]:
        rows = []
        for subset, label in [("original", "exact copies removed"), ("unseen_in_training", "unseen in training projects"), ("unseen_in_training_and_validation", "unseen in training and validation projects"), ("strict", "strict")]:
            for method in ["sup", "long", "ssl"]:
                rows.append([label, NAMES[method]] + [cell(scores, "controlled", "codebert", method, f, f"{source}_{subset}") for f, _ in BUDGETS] + [cell(scores, "controlled", "codebert", method, 0.25, f"{source}_{subset}", "rare_f1")])
        parts.append(f"### {source}\n\n" + markdown(["Subset", "Method", "macro 5%", "macro 10%", "macro 25%", "rare 25%"], rows))
        rows = [[label, interval(boot, "macro_f1", evaluation=f"{source}:eval_{s}"), interval(boot, "rare_f1", evaluation=f"{source}:eval_{s}")] for s, label in [("original", "exact copies removed"), ("unseen_in_training_and_validation", "unseen projects"), ("strict", "strict")]]
        parts.append("Standard SSL minus step-matched supervised, mean of budgets:\n\n" + markdown(["Subset", "macro F1", "rare F1"], rows))

    parts.append("## Budget-sized validation set for the checkpoint choice")
    parts.append(method_table(scores, "CodeBERT, checkpoint chosen with the small validation set", "controlled", "codebert", ["sup", "long", "ssl"], checkpoint="budget_validation"))
    parts.append(f"Standard SSL minus step-matched supervised, mean of budgets: macro F1 {interval(boot, 'macro_f1', checkpoint='budget_validation')}, rare F1 {interval(boot, 'rare_f1', checkpoint='budget_validation')}")

    chance = pd.read_csv(common.OUTPUT / "chance_reference.csv")
    chance = chance[(chance.protocol == "controlled")]
    rows = [[r.evaluation_set, r.level, r.reference, f"{r.macro_f1:.4f}", "-" if pd.isna(r.rare_f1) else f"{r.rare_f1:.4f}"] for r in chance.itertuples()]
    parts.append("## Chance reference (predictions that ignore the code)\n\n" + markdown(["Set", "Level", "Reference", "macro F1", "rare F1"], rows))

    (common.OUTPUT / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("written", common.OUTPUT / "tables.md")


if __name__ == "__main__":
    main()
