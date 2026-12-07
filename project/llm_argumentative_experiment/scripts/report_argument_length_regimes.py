"""Render the training-only length-regime report and figures from saved results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_argument_length_regimes import COHORTS, CONTRASTS, DELAY, LABELS, MODELS, WORD
from prepare_full_training import FULL

METRICS = ("roc_auc", "pair_accuracy", "log_loss", "brier")
FAMILY_LABELS = {
    "M0": "Word count", "M1": "Flexible controls", "M2": "Counts", "M3": "Strategies", "M4": "Quality",
    "M5": "+ Counts", "M6": "+ Strategies", "M7": "+ Quality", "M8": "+ Strategies and quality",
    "M9": "+ All 25 features",
}
CONTRAST_LABELS = {
    "counts_vs_word_count": "Counts vs word count",
    "strategies_vs_counts": "Strategies vs counts",
    "quality_vs_counts": "Quality vs counts",
    "excluding_counts_vs_all": "No counts vs all 25",
}
COLORS = {"specific": "#216e8a", "unrestricted": "#bb602c"}


def display_name(name):
    return name.replace("_", " ").capitalize()


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=170, facecolor="white")
    plt.close(fig)


def forest(output, data, row_key, row_labels, title, axis_label, filename, reference_line=None):
    fig, axes = plt.subplots(1, 4, figsize=(14, max(3.8, 2.2 + len(row_labels) * 0.34)),
                             sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.87))
    for ax, cohort in zip(axes, COHORTS, strict=True):
        if reference_line is not None:
            ax.axvline(reference_line, color="#737a82", linewidth=0.8, linestyle="--")
        block = data.loc[data["cohort"].eq(cohort)]
        for mode, regime, offset in (("specific", cohort, -0.13), ("unrestricted", "unrestricted", 0.13)):
            if mode == "unrestricted" and cohort == "unrestricted":
                continue
            selected = block.loc[block["training_regime"].eq(regime)].set_index(row_key).loc[list(row_labels)]
            y = np.arange(len(selected)) + (0 if cohort == "unrestricted" else offset)
            ax.hlines(y, selected["ci_low"], selected["ci_high"], color=COLORS[mode], linewidth=1.4)
            ax.scatter(selected["estimate"], y, s=23, color=COLORS[mode], zorder=2)
        ax.set_title(LABELS[cohort])
        ax.grid(axis="x", color="#e8edf1", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(row_labels)), list(row_labels.values()))
    axes[0].invert_yaxis()
    fig.suptitle(title, y=0.988, fontsize=15, fontweight="bold")
    fig.supxlabel(axis_label, fontsize=10)
    handles = [plt.Line2D([], [], color=color, marker="o", markersize=5, linestyle="", label=label)
               for color, label in zip(COLORS.values(), ["Trained on shown cohort", "Trained unrestricted"], strict=True)]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.933), ncol=2)
    save(fig, output, filename)


def coefficient_summary(coefficients):
    values = coefficients["standardized_coefficient"]
    return coefficients.assign(positive=values.gt(0), negative=values.lt(0), zero=values.eq(0)).groupby(
        ["training_regime", "model", "term"], as_index=False,
    ).agg(
        folds=("outer_fold", "nunique"), mean=("standardized_coefficient", "mean"),
        min=("standardized_coefficient", "min"), max=("standardized_coefficient", "max"),
        sd=("standardized_coefficient", "std"), positive=("positive", "sum"), negative=("negative", "sum"),
        zero=("zero", "sum"),
    )


def draw_coefficients(output, summary, ordered):
    table = summary.loc[summary["model"].eq("M9") & summary["term"].isin(ordered)]
    avg = table.pivot(index="term", columns="training_regime", values="mean").loc[ordered, list(COHORTS)]
    signs = table.assign(stable=table[["positive", "negative", "zero"]].max(axis=1).eq(table["folds"]))
    stable = signs.pivot(index="term", columns="training_regime", values="stable").reindex_like(avg)
    vmax = np.abs(avg.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(8.1, 8.8), layout="constrained")
    mesh = ax.imshow(avg, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    rows, cols = np.where(~stable.to_numpy())
    ax.scatter(cols, rows, marker="o", s=13, facecolor="white", edgecolor="#292f35", linewidths=0.6)
    ax.set_yticks(range(len(ordered)), [display_name(name) for name in ordered])
    ax.set_xticks(range(len(COHORTS)), [LABELS[cohort] for cohort in COHORTS], rotation=16, ha="right")
    ax.set_title("Argumentative coefficients in M9", loc="left", fontsize=14, fontweight="bold")
    ax.set_xlabel("Dot indicates that the sign or zero status varied across folds")
    fig.colorbar(mesh, ax=ax, shrink=0.62, label="Mean standardized coefficient")
    save(fig, output, "standardized_coefficient_stability")


def draw_distributions(output, distributions, correlations, groups):
    reply = distributions.loc[distributions["level"].eq("reply")]
    fields = [WORD, DELAY, *groups["counts"], *groups["quality"]]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.7), sharey=True, layout="constrained")
    for ax, field in zip(axes.flat, fields):
        data = reply.loc[reply["feature"].eq(field)].set_index("cohort").loc[list(COHORTS)]
        y = np.arange(len(data))[::-1]
        scale = np.log1p if field in (WORD, DELAY) else np.asarray
        ax.hlines(y, scale(data["5%"]), scale(data["95%"]), alpha=0.45, color="#216e8a")
        ax.hlines(y, scale(data["25%"]), scale(data["75%"]), linewidth=4, color="#216e8a")
        ax.scatter(scale(data["50%"]), y, s=27, color="white", edgecolor="#216e8a", zorder=2)
        ax.set_title(display_name(field), fontsize=10)
        if field in (WORD, DELAY):
            ticks = [0, 10, 30, 100, 300, 1000] if field == WORD else [0, 10, 60, 360, 1440]
            bounds = ax.get_xlim()
            displayed = [tick for tick in ticks if bounds[0] <= np.log1p(tick) <= bounds[1]]
            ax.set_xticks(np.log1p(displayed), [str(tick) for tick in displayed])
    axes[0, 0].set_yticks(y, [LABELS[cohort] for cohort in COHORTS])
    axes[1, -1].set_axis_off()
    fig.suptitle("Reply-level distributions by length regime", fontsize=15, fontweight="bold")
    fig.supxlabel("Median, interquartile range, and 5th–95th percentiles", fontsize=10)
    save(fig, output, "reply_feature_distributions")

    ordered = [*groups["counts"], *groups["quality"], *groups["strategies"]]
    rho = correlations.loc[correlations["level"].eq("reply")].pivot(index="feature", columns="cohort",
                                                                    values="spearman_rho")
    mean = reply.pivot(index="feature", columns="cohort", values="mean")
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 8.8), layout="constrained")
    for ax, values, cmap, caption, bounds in (
        (axes[0], rho, "RdBu_r", "Spearman correlation with word count", (-1, 1)),
        (axes[1], mean.reindex(groups["strategies"]), "Blues", "Mean strategy score", (0, 1)),
    ):
        matrix = values.reindex(index=ordered, columns=list(COHORTS))
        mesh = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=bounds[0], vmax=bounds[1])
        ax.set_title(caption, fontsize=11)
        ax.set_xticks(range(len(COHORTS)), [LABELS[cohort] for cohort in COHORTS], rotation=25, ha="right")
        ax.set_yticks(range(len(ordered)), [display_name(name) for name in ordered] if ax is axes[0] else [])
        fig.colorbar(mesh, ax=ax, shrink=0.67)
    fig.suptitle("Gemini features and reply length", fontsize=15, fontweight="bold")
    save(fig, output, "word_count_correlations_and_strategy_distributions")


def format_delta(row):
    return f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"


def report(output, sizes, distributions, metrics, differences, correlations):
    log_loss = differences.loc[differences["metric"].eq("log_loss")].set_index(
        ["cohort", "training_regime", "model", "reference", "reference_training_regime"],
    )

    def change(cohort, candidate, reference, reference_regime=None):
        row = log_loss.loc[(cohort, cohort, candidate, reference, reference_regime or cohort), :]
        return format_delta(row)

    lines = [
        "# Argumentative quantity and quality across length regimes", "",
        "This exploratory training-only analysis uses the 3,053 matched pairs with all 25 three-run Gemini features. "
        "Short replies have fewer than 100 words. Long replies have at least 100. Discussion membership and "
        "the original A/B orientations determine the archived outer folds. A discussion can contribute pairs "
        "to several regimes, so subgroup discussion counts can overlap.", "",
        "## Main findings", "",
        f"- Word count alone beat argumentative counts alone on unrestricted pairs. The counts-minus-word-count "
        f"log-loss change was {change('unrestricted', 'M2', 'M0')}. On the same cohort, the quality-minus-counts "
        f"change was {change('unrestricted', 'M4', 'M2')}, with uncertainty spanning zero.",
        f"- Quality provided the largest single-family log-loss reduction beyond controls on unrestricted and "
        f"Long–Long pairs. The changes were {change('unrestricted', 'M7', 'M1')} and "
        f"{change('long_long', 'M7', 'M1')}, respectively. On Mixed pairs, counts had the largest single-family "
        f"point improvement at {change('mixed', 'M5', 'M1')}.",
        f"- The all-feature model raised log loss by {change('short_short', 'M9', 'M1')} relative to Short–Short "
        f"controls. The Short–Short fit also had higher log loss than the unrestricted all-feature model on the "
        f"same short pairs, with a change of {change('short_short', 'M9', 'M9', 'unrestricted')}.",
        f"- Dropping the two counts from the all-feature model produced little change on unrestricted and "
        f"Long–Long pairs. Log-loss changes were {change('unrestricted', 'M8', 'M9')} and "
        f"{change('long_long', 'M8', 'M9')}. Mixed pairs showed a small increase of "
        f"{change('mixed', 'M8', 'M9')}.", "",
        "Brackets contain 95% paired discussion-bootstrap intervals. The patterns are exploratory.", "",
        "## Cohort and feature audit", "",
        "| Evaluation cohort | Pairs | Discussions | Unique replies | Fold 1 pairs (discussions) | Fold 2 | Fold 3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sizes.itertuples():
        folds = [f"{getattr(row, f'fold_{i}_pairs'):,} ({getattr(row, f'fold_{i}_discussions'):,})" for i in (1, 2, 3)]
        lines.append(f"| {LABELS[row.cohort]} | {row.pairs:,} | {row.discussions:,} | {row.unique_replies:,} | "
                     + " | ".join(folds) + " |")
    fields = [WORD, DELAY, "claim_count", "premise_count", "reasoning_development", "evidence_integration", "op_relevance"]
    median = distributions.loc[distributions["level"].eq("reply")].pivot(index="cohort", columns="feature", values="50%")
    lines.extend([
        "", "Reply-level medians use unique replies within each cohort. Strategy scores are means of binary "
        "Gemini annotations and can be fractional. The distribution export also includes signed A-minus-B pairs.", "",
        "| Cohort | Words | Delay (min) | Claims | Premises | Reasoning | Evidence | OP relevance |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cohort in COHORTS:
        lines.append(f"| {LABELS[cohort]} | " + " | ".join(f"{x:.2f}" for x in median.loc[cohort, fields]) + " |")
    rho = correlations.loc[correlations["level"].eq("reply") & correlations["cohort"].eq("unrestricted")
                           ].set_index("feature")["spearman_rho"]
    focus = ["claim_count", "premise_count", "reasoning_development", "evidence_integration", "op_relevance"]
    lines.extend([
        "", "Unrestricted reply-level Spearman correlations with word count were "
        + ", ".join(f"{display_name(name).lower()} {rho[name]:+.3f}" for name in focus) + ".", "",
        "## Modeling and validation", "",
        "M0 and M1 use the same signed raw word-count term and signed reply-level spline basis for log1p word count. "
        "M1 adds signed log1p delay and its spline. Each spline uses four quantile knots, degree three, and linear "
        "extrapolation. Spline knots and scalers are fitted inside each training partition. The logistic model "
        "uses uncentered scaling and no intercept to preserve A/B symmetry. Exact 0.5 predictions receive half "
        "credit for pair accuracy, which makes accuracy invariant to swapping A and B.", "",
        "Each model and training cohort uses grouped inner validation to choose L1 or L2 and "
        "C from 0.001, 0.01, 0.1, 1, and 10 by mean validation log loss. The pooled outer predictions "
        "and paired differences use 1,000 discussion-bootstrap draws. The intervals are nominal exploratory "
        "intervals across multiple comparisons. Differences between length regimes are descriptive and do "
        "not identify causal effects.", "",
        "## Performance by training and evaluation cohort",
    ])
    for cohort in COHORTS:
        block = metrics.loc[metrics["cohort"].eq(cohort)]
        lines.extend([
            "", f"### {LABELS[cohort]}", "",
            "| Training cohort | Model | ROC-AUC | Accuracy | Log loss | Brier |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for regime in dict.fromkeys([cohort, "unrestricted"]):
            wide = block.loc[block["training_regime"].eq(regime)].pivot(
                index="model", columns="metric", values="estimate",
            ).loc[list(MODELS)]
            for model, values in wide.iterrows():
                lines.append(f"| {LABELS[regime]} | {model} {MODELS[model][0]} | "
                             f"{values.roc_auc:.4f} | {values.pair_accuracy:.2%} | "
                             f"{values.log_loss:.4f} | {values.brier:.4f} |")

    lines.extend([
        "", "## Paired feature-family changes", "",
        "Differences are candidate minus reference. A positive AUC change or a negative log-loss change favors "
        "the candidate. The table uses regime-specific fits. The paired export includes the other metrics and "
        "the same contrasts using unrestricted fits scored on the identical subgroup observations.", "",
        "| Cohort | Contrast | Δ ROC-AUC [95% CI] | Δ log loss [95% CI] |",
        "| --- | --- | ---: | ---: |",
    ])
    for cohort in COHORTS:
        block = differences.loc[differences["cohort"].eq(cohort) & differences["training_regime"].eq(cohort)
                                & differences["reference_training_regime"].eq(cohort)]
        for model, reference, contrast in CONTRASTS:
            pair = block.loc[block["comparison"].eq(contrast)].set_index("metric")
            title = CONTRAST_LABELS[contrast] if contrast in CONTRAST_LABELS else f"{model} vs {reference}"
            lines.append(f"| {LABELS[cohort]} | {title} | {format_delta(pair.loc['roc_auc'])} | "
                         f"{format_delta(pair.loc['log_loss'])} |")
    lines.extend([
        "", "## Regime-specific vs unrestricted training", "",
        "The table compares the two training policies on the same evaluation pairs. "
        "The full paired export includes M0–M9.", "",
        "| Evaluation cohort | Model | Δ ROC-AUC [95% CI] | Δ log loss [95% CI] |",
        "| --- | --- | ---: | ---: |",
    ])
    trained = differences.loc[differences["comparison"].eq("subgroup_vs_unrestricted_training")]
    for cohort in COHORTS[1:]:
        for model in ("M0", "M1", "M8", "M9"):
            pair = trained.loc[trained["cohort"].eq(cohort) & trained["model"].eq(model)].set_index("metric")
            lines.append(f"| {LABELS[cohort]} | {model} {MODELS[model][0]} | "
                         f"{format_delta(pair.loc['roc_auc'])} | {format_delta(pair.loc['log_loss'])} |")
    lines.extend([
        "", "## Figures and data", "",
        "- [Feature-family performance](feature_family_performance.png), "
        "[incremental value beyond controls](incremental_beyond_controls.png), and "
        "[count comparisons](count_vs_non_count.png)",
        "- [Coefficient stability](standardized_coefficient_stability.png), "
        "[reply distributions](reply_feature_distributions.png), and "
        "[word-count correlations and strategy distributions](word_count_correlations_and_strategy_distributions.png)",
        "- [Cohort audit](cohort_sizes.parquet), [feature distributions](feature_distributions.parquet), "
        "[correlations](word_count_correlations.parquet), and [pair assignments](cohort_assignments.parquet)",
        "- [All metrics and intervals](performance.parquet), [paired comparisons](paired_intervals.parquet), "
        "[out-of-fold predictions](oof_predictions.parquet), and [selected hyperparameters](selected_hyperparameters.parquet)",
        "- [Inner-validation scores](inner_validation.parquet), [inner discussion assignments](inner_split_assignments.parquet), "
        "and [preprocessing partitions](fit_partitions.parquet)",
        "- [Fold coefficients](fold_coefficients.parquet), [coefficient stability table](coefficient_stability.parquet), "
        "and [protocol with input fingerprints](protocol.json)", "",
        "To regenerate from the repository root, run the evaluation followed by the report script.", "",
        "```bash",
        ".venv/bin/python project/llm_argumentative_experiment/scripts/evaluate_argument_length_regimes.py",
        ".venv/bin/python project/llm_argumentative_experiment/scripts/report_argument_length_regimes.py",
        "```", "",
    ])
    (output / "argument_length_regimes_report.md").write_text("\n".join(lines), encoding="utf-8")


def render(output):
    sizes = pd.read_parquet(output / "cohort_sizes.parquet")
    distributions = pd.read_parquet(output / "feature_distributions.parquet")
    correlations = pd.read_parquet(output / "word_count_correlations.parquet")
    performance = pd.read_parquet(output / "performance.parquet")
    differences = pd.read_parquet(output / "paired_intervals.parquet")
    coefficients = coefficient_summary(pd.read_parquet(output / "fold_coefficients.parquet"))
    coefficients.to_parquet(output / "coefficient_stability.parquet", index=False)
    groups = json.loads((output / "protocol.json").read_text())["feature_groups"]
    report(output, sizes, distributions, performance, differences, correlations)
    forest(output, performance.loc[performance["metric"].eq("roc_auc")], "model", FAMILY_LABELS,
           "Predictive performance by feature family and length regime", "ROC-AUC with 95% discussion interval",
           "feature_family_performance")
    loss = differences.loc[differences["metric"].eq("log_loss")]
    benefit = loss.assign(estimate=-loss["difference"], ci_low=-loss["ci_high"], ci_high=-loss["ci_low"])
    incremental = {f"M{i}_vs_controls": FAMILY_LABELS[f"M{i}"] for i in range(5, 10)}
    forest(output, benefit.loc[benefit["comparison"].isin(incremental)], "comparison", incremental,
           "Incremental value beyond length and timing", "Log-loss improvement with 95% paired interval",
           "incremental_beyond_controls", reference_line=0)
    forest(output, benefit.loc[benefit["comparison"].isin(CONTRAST_LABELS)], "comparison", CONTRAST_LABELS,
           "Argument counts, word count, and non-count features", "Log-loss improvement with 95% paired interval",
           "count_vs_non_count", reference_line=0)
    draw_coefficients(output, coefficients, [*groups["counts"], *groups["quality"], *groups["strategies"]])
    draw_distributions(output, distributions, correlations, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL / "predictive/argument_length_regimes")
    render(parser.parse_args().output)
