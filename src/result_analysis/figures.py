"""Figures of the controlled experiments, made only from the tables and saved predictions.

  python src/result_analysis/figures.py
Run score_tables.py and paired_bootstrap.py first. Output: figures/controlled/ (PNG and PDF; only the PNG files are published, PDF files are ignored by git).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import common

FOLDER = common.ROOT / "figures" / "controlled"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed color and marker per method. Colors checked for color-blind separation; the marker is the second cue.
STYLE = {"sup": ("#257de0", "o", "Short supervised"), "long": ("#f47230", "s", "Step-matched supervised"), "ssl": ("#00b894", "^", "Standard SSL")}
ARMS = {"ssl": "SSL, standard", "sslclass": "SSL, class-aware selection", "ssllong": "SSL, long teacher", "sslpool": "SSL, mixed pool"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(figure, name):
    FOLDER.mkdir(parents=True, exist_ok=True)
    for kind in ["pdf", "png"]:
        figure.savefig(FOLDER / f"{name}.{kind}", bbox_inches="tight", dpi=200)
    plt.close(figure)


def scores(**wanted):
    table = pd.read_csv(common.OUTPUT / "scores_mean_sd.csv")
    wanted = {"checkpoint": "full_validation", "evaluation_set": "test", "level": "fine", **wanted}
    for column, value in wanted.items():
        table = table[table[column] == value]
    return table


def chance(protocol="controlled", metric="macro_f1"):
    table = pd.read_csv(common.OUTPUT / "chance_reference.csv")
    part = table[(table.protocol == protocol) & (table.evaluation_set == "eval_test") & (table.level == "fine") & table.reference.str.endswith("random")]
    return part[metric].min(), part[metric].max()


def budget_panel(axis, metric, encoder, title):
    low, high = chance(metric=metric)
    axis.axhspan(low, high, color=GRID, lw=0)
    for offset, (method, (color, marker, label)) in enumerate(STYLE.items()):
        part = scores(protocol="controlled", encoder=encoder, method=method).sort_values("label_fraction")
        x = np.arange(len(part)) + (offset - 1) * 0.12
        axis.errorbar(x, part[f"{metric}_mean"], yerr=part[f"{metric}_std"], color=color, marker=marker, ms=6, lw=2, capsize=2, label=label)
    axis.set_xticks(range(3), ["5%", "10%", "25%"])
    axis.set_xlabel("Labeled share of training data")
    axis.set_title(title, loc="left", fontsize=9)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)


def main_comparison():
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    budget_panel(axes[0], "macro_f1", "codebert", "Macro-F1 (all test classes)")
    budget_panel(axes[1], "rare_f1", "codebert", "Rare-class F1 (own scale)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    figure.text(0.5, -0.03, "CodeBERT, test set, mean of 5 seeds; bars show the standard deviation. Gray band: between the means of two random-guessing references.", ha="center", color=MUTED, fontsize=8)
    figure.tight_layout()
    save(figure, "supervised_long_ssl")


def encoders():
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    budget_panel(axes[0], "macro_f1", "codebert", "CodeBERT, macro-F1")
    budget_panel(axes[1], "macro_f1", "unixcoder", "UniXcoder, macro-F1")
    axes[0].set_ylim(0, 0.037)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    figure.tight_layout()
    save(figure, "second_encoder")


def forest(rows, labels, name, title, metric_names=("macro_f1", "rare_f1")):
    """One horizontal interval per comparison. `rows` is a list of filters on the bootstrap table."""
    table = pd.read_csv(common.OUTPUT / "paired_bootstrap.csv", dtype={"label_percent": str})
    table = table[(table.label_percent == "mean of budgets") & (table.checkpoint == "full_validation") & (table.level == "fine") & (table.evaluation_set == "eval_test")]
    figure, axes = plt.subplots(1, len(metric_names), figsize=(7.2, 0.38 * len(labels) + 1.1), sharey=True)
    for axis, metric in zip(axes, metric_names):
        for i, wanted in enumerate(rows):
            part = table[table.metric == metric]
            for column, value in wanted.items():
                part = part[part[column] == value]
            row = part.iloc[0]
            clear = row.ci_excludes_zero
            axis.plot([row.ci_low, row.ci_high], [i, i], color=INK, lw=2, solid_capstyle="round")
            axis.plot(row.difference, i, marker="o", ms=7, mec=INK, mfc=INK if clear else "white")
        axis.axvline(0, color=MUTED, lw=1, ls="--")
        axis.set_title({"macro_f1": "Difference in macro-F1", "rare_f1": "Difference in rare-class F1"}[metric], loc="left", fontsize=9)
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelsize=7)
        axis.locator_params(axis="x", nbins=5)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    figure.suptitle(title, x=0.01, ha="left", fontsize=10)
    figure.text(0.5, -0.02, "Mean over the 3 label budgets. Lines: 95% project bootstrap interval. Filled point: interval excludes zero.", ha="center", color=MUTED, fontsize=8)
    figure.tight_layout()
    save(figure, name)


def forests():
    base = {"protocol": "controlled", "encoder": "codebert"}
    forest([{**base, "a": a, "b": "long"} for a in ARMS], list(ARMS.values()), "improved_ssl", "SSL arm minus step-matched supervised (CodeBERT)")
    forest([{**base, "a": a, "b": "ssl"} for a in list(ARMS)[1:]], list(ARMS.values())[1:], "improved_vs_standard_ssl", "Improved SSL arm minus standard SSL (CodeBERT)")
    settings = [("controlled", "codebert", "Main split, CodeBERT"), ("controlled", "unixcoder", "Main split, UniXcoder"), ("confirmation", "codebert", "Second split (seed 2026)"), ("single_label", "codebert", "Single-label rule")]
    forest([{"protocol": p, "encoder": e, "a": "ssl", "b": "long"} for p, e, _ in settings], [s[2] for s in settings], "confirmation_settings", "Standard SSL minus step-matched supervised")


def pseudo_label_quality():
    table = pd.read_csv(common.OUTPUT / "pseudo_label_summary.csv")
    table = table[(table.protocol == "controlled") & (table.encoder == "codebert") & table.method.isin(list(ARMS))]
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for axis, percent in zip(axes, [5, 10, 25]):
        part = table[table.fraction == percent].set_index("method").loc[list(ARMS)]
        bars = axis.barh(range(len(part)), part.pseudo_precision, color="#257de0", height=0.6)
        axis.bar_label(bars, labels=[f"{v:.0%}" for v in part.pseudo_precision], padding=2, fontsize=8, color=INK)
        axis.set_title(f"{percent}% labels", loc="left", fontsize=9)
        axis.set_xlim(0, 0.7)
        axis.xaxis.set_visible(False)
        axis.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(ARMS)), list(ARMS.values()))
    axes[0].invert_yaxis()
    figure.suptitle("Share of pseudo-labels that are correct (checked afterwards with hidden labels)", x=0.01, ha="left", fontsize=10)
    figure.tight_layout()
    save(figure, "pseudo_label_precision")


def confusion(run_id="controlled-codebert-fullsup-full-s0", top=12):
    rows = common.evaluation_rows(run_id)
    true_classes = list(rows.truth.value_counts().index[:top])
    guessed = list(rows[rows.truth.isin(true_classes)].guess.value_counts().index)
    columns = true_classes + [c for c in guessed if c not in true_classes][:4]
    kept = rows[rows.truth.isin(true_classes)]
    counts = pd.crosstab(kept.truth, kept.guess.where(kept.guess.isin(columns), "other")).reindex(index=true_classes, columns=columns + ["other"], fill_value=0)
    share = counts.div(counts.sum(axis=1), axis=0)
    counts.to_csv(common.OUTPUT / "confusion_matrix_full_label.csv")
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    image = axis.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"]), vmin=0, vmax=max(0.3, share.to_numpy().max()), aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            value = share.iat[i, j]
            if value >= 0.05:
                axis.text(j, i, f"{value * 100:.0f}", ha="center", va="center", fontsize=7, color="white" if value > 0.18 else INK)
        if true_classes[i] in columns:
            axis.add_patch(plt.Rectangle((columns.index(true_classes[i]) - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1))
    axis.set_xticks(range(share.shape[1]), share.columns, rotation=90, fontsize=7)
    axis.set_yticks(range(share.shape[0]), [f"{c} (n={n})" for c, n in zip(true_classes, counts.sum(axis=1))], fontsize=7)
    axis.set_xlabel("Predicted CWE")
    axis.set_ylabel("True CWE")
    axis.set_title("Full-label CodeBERT on the test set: percent of each true class (12 largest)", loc="left", fontsize=9)
    figure.colorbar(image, shrink=0.6, label="share of row")
    save(figure, "confusion_matrix_full_label")


def method_diagram():
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 60)
    axis.axis("off")

    def box(x, y, w, h, text, face="#f5f5f5"):
        axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=face, ec="#999999", lw=1))
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(a, b):
        axis.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=1, shrinkA=0, shrinkB=0))

    box(1, 25, 18, 12, "DiverseVul\nvulnerable functions\nproject-wise split")
    box(25, 44, 18, 10, "Labeled set\n5%, 10% or 25%")
    box(25, 6, 18, 12, "Unlabeled set\n(labels hidden;\nmixed-pool arm adds\nnon-vulnerable code)")
    box(48, 49, 25, 8, "Step-matched supervised\nsame steps as SSL", "#fde6da")
    box(48, 33, 25, 8, "Short supervised\n10 epochs", "#dcebfb")
    box(48, 6, 25, 12, "Teacher labels the\nunlabeled set; a selection\nrule keeps part of them")
    box(78, 6, 20, 12, "SSL student\nlabeled set +\npseudo-labels", "#d9f4ed")
    box(78, 36, 20, 18, "Test: DiverseVul\ntest projects,\nBigVul, MegaVul\n\nmacro-F1, rare-class F1,\nproject bootstrap")
    arrow((19.8, 33), (24.4, 48))
    arrow((19.8, 29), (24.4, 12))
    arrow((43.8, 51), (47.4, 53))
    arrow((43.8, 47), (47.4, 38))
    arrow((43.8, 12), (47.4, 12))
    arrow((56, 32.4), (56, 18.8))
    axis.text(57.5, 25.5, "teacher = short model\n('long teacher' arm: the\nstep-matched model)", fontsize=6.5, color=MUTED, va="center")
    arrow((73.8, 12), (77.4, 12))
    arrow((73.8, 53), (77.4, 49))
    arrow((73.8, 37), (77.4, 41))
    arrow((88, 18.8), (88, 35.4))
    axis.text(1, 0, "The validation set chooses the checkpoint of every model. Test labels are never used for training or choices.", fontsize=7.5, color=MUTED)
    save(figure, "method_overview")


if __name__ == "__main__":
    method_diagram()
    main_comparison()
    encoders()
    forests()
    pseudo_label_quality()
    confusion()
    print("figures written to", FOLDER)
