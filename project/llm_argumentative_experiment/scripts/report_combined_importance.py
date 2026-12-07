"""Generate the combined training feature-importance report and scientific figures."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explicit_feature_selection import FOCUS
from fit_combined_importance import FULL, MODEL_LABELS, MODELS, OUTPUT_NAME, REGIMES, WORD, label

FAMILIES = ["family_controls", "linguistic_features", "argumentative_counts",
            "argumentative_strategies", "argumentative_quality"]
COMBINED = ["controls_raw", "controls_density", "p6_raw", "p6_density"]
COLORS = ["#245d85", "#af602e", "#4a7c59", "#7556a0"]
FAMILY_COLORS = dict(zip(FAMILIES, [*COLORS, "#908036"], strict=True))


def read(output, name):
    return pd.read_parquet(output / f"{name}.parquet")


def save(fig, output, filename):
    fig.savefig(output / f"{filename}.png", dpi=150, facecolor="white")
    plt.close(fig)


def log_loss(frame, regime="unrestricted"):
    return frame.loc[frame["metric"].eq("log_loss") & frame["regime"].eq(regime)]


def findings(frame, model, target, regime="unrestricted"):
    row = log_loss(frame, regime)
    found = row.loc[row["model"].eq(model) & row["target"].eq(target)]
    if len(found) != 1:
        return None
    return next(found.itertuples())


def value(row, signed=True):
    if row is None:
        return "—"
    return f"{row.importance:+.5f} [{row.ci_low:+.5f}, {row.ci_high:+.5f}]" if signed else f"{row.importance:.5f}"


def ranking_chart(output, drop, perm, features):
    first = log_loss(drop).query("model == 'p6_raw' and target in @features").sort_values("importance")
    second = log_loss(perm).query("model == 'p6_raw'").set_index("target").loc[first.target]
    fig, ax = plt.subplots(figsize=(9.8, 10.3), layout="constrained")
    y = np.arange(len(first))
    for table, name, color, offset in ((first, "Drop column and refit", COLORS[0], -.15),
                                      (second, "Permutation", COLORS[1], .15)):
        ax.hlines(y + offset, table.ci_low, table.ci_high, color=color, lw=1.25)
        ax.scatter(table.importance, y + offset, s=15, color=color, label=name, zorder=3)
    ax.axvline(0, color="#677483", lw=.8, ls="--")
    ax.set_yticks(y, [label(feature) for feature in first.target], fontsize=8)
    ax.set_xlabel("Increase in out-of-fold log loss")
    ax.grid(axis="x", color="#e5ebef")
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle("Individual feature importance in P6 + raw argumentative features", fontweight="bold")
    save(fig, output, "combined_feature_importance_ranking")


def heatmap(output, drop, perm, features):
    order = (log_loss(drop).query("model=='p6_raw'").set_index("target")["importance"]
             .reindex(features).sort_values(ascending=False).index)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 10.4), layout="constrained")
    limit = .025
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#edf0f2")
    for ax, frame, method in zip(axes, [drop, perm], ["Drop column and refit", "Permutation"], strict=True):
        data = log_loss(frame).pivot(index="target", columns="model", values="importance").reindex(
            index=order, columns=list(MODELS),
        )
        im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
        ax.set_title(method)
        ax.set_xticks(range(len(MODELS)), [MODEL_LABELS[model] for model in MODELS], rotation=40, ha="right")
        ax.set_yticks(range(len(order)), [label(feature) for feature in order] if ax is axes[0] else [], fontsize=8)
    fig.colorbar(im, ax=axes, shrink=.64, extend="both", label="Out-of-fold log-loss increase")
    fig.suptitle("Shared predictors across all model configurations", fontweight="bold")
    save(fig, output, "importance_heatmap")


def family_forest(output, frame, filename, title):
    targets = [*FAMILIES, "argumentative_all", "focus_joint"]
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 5.1), sharex=True, sharey=True, layout="constrained")
    for ax, model, color in zip(axes, COMBINED, COLORS, strict=True):
        ax.set_title(MODEL_LABELS[model], fontsize=10)
        ax.axvline(0, color="#677483", lw=.8, ls="--")
        ax.grid(axis="x", color="#e5ebef")
        for y, target in enumerate(targets):
            result = findings(frame, model, target)
            if result is not None:
                ax.hlines(y, result.ci_low, result.ci_high, color=color, lw=1.5)
                ax.scatter(result.importance, y, color=color, s=20, zorder=3)
    axes[0].set_yticks(range(len(targets)), [label(name) for name in targets])
    axes[0].invert_yaxis()
    fig.suptitle(title, fontweight="bold")
    fig.supxlabel("Increase in out-of-fold log loss and 95% paired discussion intervals", fontsize=10)
    save(fig, output, filename)


def coefficients_plot(output, coeff, order):
    frame = coeff.query("model == 'p6_raw'")
    fig, ax = plt.subplots(figsize=(8.7, 9.8), layout="constrained")
    for fold, color, offset in zip(sorted(frame.fold.unique()), COLORS[:3], [-.2, 0, .2], strict=True):
        take = frame.loc[frame["fold"].eq(fold)].set_index("feature").loc[order]
        ax.scatter(take.coefficient_l2_norm, np.arange(len(order)) + offset, s=19, color=color, label=f"Fold {fold}")
    ax.set_yticks(range(len(order)), [label(feature) for feature in order], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e5ebef")
    ax.legend(frameon=False)
    ax.set_xlabel("L2 norm of standardized coefficients, with spline terms grouped")
    fig.suptitle("Outer-fold coefficient stability in P6 + raw", fontweight="bold")
    save(fig, output, "coefficient_stability")


def correlation_figures(output, correlation, drop, audit):
    linguistic = audit.loc[audit["source"].eq("P6"), "feature"].tolist()
    argumentative = audit.loc[audit["source"].eq("Gemini"), "feature"].tolist()
    unrestricted = correlation.query("regime=='unrestricted' and level=='signed_pair' and statistic=='spearman'")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 9.4), layout="constrained")
    for ax, mode in zip(axes, ("raw", "density"), strict=True):
        frame = unrestricted.query("representation==@mode").pivot(index="feature", columns="other_feature",
                                                                   values="correlation")
        im = ax.imshow(frame.loc[argumentative, linguistic], aspect="auto", cmap="RdBu_r", vmin=-.8, vmax=.8)
        ax.set_title("Raw counts" if mode == "raw" else "Counts per 100 words")
        ax.set_xticks(range(len(linguistic)), [label(name) for name in linguistic], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(argumentative)), [label(name) for name in argumentative] if ax is axes[0] else [],
                      fontsize=8)
    fig.colorbar(im, ax=axes, shrink=.66, extend="both", label="Spearman correlation (signed pair)")
    fig.suptitle("Correlations between P6 and argumentative predictors", fontweight="bold")
    save(fig, output, "p6_argumentative_correlation_heatmap")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), layout="constrained", sharex=True, sharey=True)
    for ax, mode in zip(axes, ("raw", "density"), strict=True):
        model = f"p6_{mode}"
        xx = unrestricted.query("representation == @mode and other_feature == @WORD and feature != @WORD")
        yy = log_loss(drop).query("model == @model")
        joined = xx.merge(yy[["target", "importance"]], left_on="feature", right_on="target").merge(
            audit[["feature","family"]], on="feature",
        )
        for family, group in joined.groupby("family"):
            ax.scatter(group.correlation, group.importance, s=24, color=FAMILY_COLORS[family], label=label(family))
        for name in (*FOCUS, "claim_count", "premise_count"):
            point = next(joined.loc[joined["feature"].eq(name)].itertuples())
            offset = (5, 7) if name in (FOCUS[0], "claim_count") else (5, -12)
            ax.annotate(label(name), (point.correlation, point.importance), xytext=offset,
                        textcoords="offset points", fontsize=8)
        ax.axhline(0, color="#677483", lw=.8, ls="--")
        ax.axvline(0, color="#677483", lw=.8, ls="--")
        ax.set_title(MODEL_LABELS[model], fontsize=10)
    axes[0].set_ylabel("Refitted drop-column log-loss importance")
    fig.supxlabel("Spearman correlation with signed word-count difference", fontsize=10)
    fig.suptitle("Association with length and predictive importance", fontweight="bold")
    save(fig, output, "importance_vs_word_count_correlation")


def density_slope(output, drop, features):
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6.6), layout="constrained")
    rankings = log_loss(drop).loc[log_loss(drop)["target"].isin(features)].copy()
    rankings["rank_by_drop_log_loss"] = rankings.groupby("model")["importance"].rank(ascending=False, method="min")
    for ax, base in zip(axes, ("controls", "p6"), strict=True):
        before = rankings.loc[rankings.model.eq(f"{base}_raw")].set_index("target")["rank_by_drop_log_loss"]
        after = rankings.loc[rankings.model.eq(f"{base}_density")].set_index("target")["rank_by_drop_log_loss"]
        special = {"claim_count", "premise_count", *FOCUS}
        kept = set(before.nsmallest(9).index) | set(after.nsmallest(9).index) | special
        for feature in sorted(kept):
            color = COLORS[1] if feature in special else "#7b909d"
            ranks = [before.loc[feature], after.loc[feature]]
            ax.plot([0, 1], ranks, color=color, linewidth=1.1, marker="o", markersize=3)
            ax.annotate(label(feature), (1, ranks[1]), xytext=(6, 0), textcoords="offset points", fontsize=8)
        ax.set(xlim=(-.10, 1.7), ylim=(len(before) + 1, 0), title=MODEL_LABELS[base])
        ax.set_xticks([0, 1], ["Raw counts", "Counts per 100 words"])
        ax.set_ylabel("Refitted log-loss importance rank")
        ax.grid(axis="y", color="#e5ebef")
    fig.suptitle("Raw-to-density shifts in feature importance", fontweight="bold")
    save(fig, output, "raw_to_density_rank_slope")
    rankings.to_csv(output / "feature_importance_rankings.csv", index=False)


def subgroup_plot(output, drop):
    selected = ["family_controls", "linguistic_features", "argumentative_counts", "argumentative_quality", "focus_joint"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, regime in zip(axes, REGIMES, strict=True):
        for index, name in enumerate(selected):
            for model, color, position in (("p6_raw", COLORS[0], -.14), ("p6_density", COLORS[1], .14)):
                row = findings(drop, model, name, regime)
                ax.hlines(index + position, row.ci_low, row.ci_high, color=color, lw=1.4)
                ax.scatter(row.importance, index + position, color=color, s=19, zorder=2)
        ax.set_title(f"{REGIMES[regime]} · n={row.pairs:,}", fontsize=10)
        ax.axvline(0, ls="--", lw=.8, color="#677483")
        ax.grid(axis="x", color="#e5ebef")
    axes[0].set_yticks(range(len(selected)), [label(name) for name in selected])
    axes[0].invert_yaxis()
    fig.supxlabel("Increase in log loss after refitting, with 95% paired discussion intervals", fontsize=10)
    fig.suptitle("Reliance by recipient length regime · P6 with raw (blue) or density (orange)", fontweight="bold")
    save(fig, output, "length_regime_importance")


def report(output, drop, perm, audit):
    protocol = json.loads((output / "protocol.json").read_text())
    correlation = read(output, "feature_correlations")
    reference = read(output, "reference_performance")
    contrib = read(output, "contribution_summary")
    coeff = read(output, "coefficient_blocks_by_fold")
    focus_coefficients = read(output, "term_coefficient_stability").query("feature in @FOCUS").pivot(
        index="feature", columns="model", values="mean_absolute",
    )
    permutation_audit = read(output, "permutation_audit")
    shared_drop = read(output, "drop_column_shared_predictor_changes")
    joint_drop = read(output, "drop_column_evidence_reasoning_joint")
    features = audit["feature"].tolist()
    ranking = log_loss(drop).query("model=='p6_raw' and target in @features").sort_values("importance", ascending=False)
    best = list(ranking.head(5).itertuples())
    ranking_chart(output, drop, perm, features)
    heatmap(output, drop, perm, features)
    family_forest(output, perm, "grouped_permutation_importance", "Grouped validation-fold permutation importance")
    family_forest(output, drop, "grouped_drop_column_forest", "Grouped drop-column importance after nested refitting")
    coefficients_plot(output, coeff, ranking["target"].tolist())
    correlation_figures(output, correlation, drop, audit)
    density_slope(output, drop, features)
    subgroup_plot(output, drop)

    p6_all = findings(drop, "p6_raw", "argumentative_all")
    control_all = findings(drop, "controls_raw", "argumentative_all")
    shift = next(log_loss(shared_drop).query("model=='p6_raw' and reference_model=='controls_raw' and target=='argumentative_all'").itertuples())
    individual_shifts = log_loss(shared_drop).query(
        "model=='p6_raw' and reference_model=='controls_raw' and target in @features"
    ).sort_values("importance")
    attenuation = individual_shifts.loc[individual_shifts["importance"].lt(0)].head(4)
    changes = read(output, "reference_paired_performance_changes")
    text = [
        "# Combined linguistic and argumentative feature importance", "",
        "This interpretation study uses the fixed **3,053 Gemini-complete training pairs**. "
        "All four reference models reproduced their archived out-of-fold probabilities exactly. "
        "The two count-density models use the same three discussion-grouped outer folds and training-only "
        "inner tuning. Positive importance means that perturbing or removing a predictor worsened performance. "
        "Log loss is the common importance scale throughout this report.", "",
        "## Relative reliance and overlap", "",
        "The largest individual refitted log-loss changes for P6 + raw were "
        + ", ".join(f"{label(row.target)} {row.importance:+.4f}" for row in best) + ".", "",
        f"Removing all argumentative features raised log loss by {value(control_all)} with controls as the "
        f"remaining predictors and by {value(p6_all)} when P6 was present. The paired change in that reliance "
        f"after adding P6 was {value(shift)}. Both ablations retuned regularization within the archived inner folds.",
        "", "This attenuation is consistent with overlapping predictive information between P6 and Gemini. "
        "The predictive removal tests quantify how much the remaining variables recovered after refitting. "
        "Individual and joint importance need not add because predictors correlate, regularization is "
        "retuned, and log loss is nonlinear.", "",
        "## Feature definition and normalization audit", "",
        "The 35 original inputs comprise word count and reply timing, eight additional P6 features, and 25 "
        "argumentative features. Word count is a raw count used as a length control. Reply delay, mean content-word "
        "Zipf score, net sentiment, and OP cosine are continuous. The link indicator and four ConvoKit strategies "
        "are binary detections. The Gemini inputs contain 20 averaged binary detections, three averaged ordinal "
        "ratings, and two averaged occurrence counts. The full feature audit records every input and decision.", "",
        "Only claim and premise counts were divided by each reply’s word count and multiplied by 100 before "
        "forming signed A-minus-B differences. P6 has no eligible frequency counts. The density study therefore "
        "uses one distinct normalized representation under each baseline. The fixed cohort contained zero zero-word "
        "replies. Valid zero counts remain zero, and the implementation rejects nonpositive denominators. "
        "Raw word count and both nonlinear controls retain their original model roles.", "",
        "## Out-of-fold metrics", "",
        "| Configuration | AUC | Accuracy | Log loss | Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    wide = reference.query("regime=='unrestricted'").pivot(index="model", columns="metric", values="estimate")
    for model in MODELS:
        row = wide.loc[model]
        text.append(f"| {MODEL_LABELS[model]} | {row.roc_auc:.4f} | {row.pair_accuracy:.2%} | "
                    f"{row.log_loss:.4f} | {row.brier:.4f} |")
    density_changes = log_loss(changes).loc[
        (changes["model"].eq("p6_density") & changes["reference_model"].eq("p6_raw"))
        | (changes["model"].eq("controls_density") & changes["reference_model"].eq("controls_raw"))
    ]
    text.extend(["", "Paired density-minus-raw log-loss changes on the unrestricted training cohort were "
                 + " and ".join(f"{MODEL_LABELS[row.model]} {row.difference:+.4f} "
                                f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}]"
                                for row in density_changes.itertuples()) + ". The intervals retain the outer predictions "
                 "for each configuration.", ""])
    text.extend([
        "", "## Five-family importance", "",
        "Brackets give 95% discussion-bootstrap intervals. Controls include word count and timing, with all "
        "their spline terms grouped. The linguistic family contains the eight additional P6 predictors.", "",
        "| Configuration | Family | Permutation | Drop column and refit |",
        "| --- | --- | ---: | ---: |",
    ])
    for model in MODELS:
        for family in FAMILIES:
            refit = findings(drop, model, family)
            if refit is not None:
                text.append(f"| {MODEL_LABELS[model]} | {label(family)} | "
                            f"{value(findings(perm, model, family))} | {value(refit)} |")
    text.extend([
        "", "## Evidence integration and reasoning development", "",
        "| Configuration | Feature removal or perturbation | Permutation | Drop column and refit |",
        "| --- | --- | ---: | ---: |",
    ])
    for model in COMBINED:
        for feature in (*FOCUS, "focus_joint"):
            text.append(f"| {MODEL_LABELS[model]} | {label(feature)} | {value(findings(perm, model, feature))} | "
                        f"{value(findings(drop, model, feature))} |")
    selected_joint = next(log_loss(joint_drop).query(
        "model=='p6_raw' and target=='joint_minus_sum_of_individual'"
    ).itertuples())
    if not attenuation.empty:
        text.extend([
            "", "The largest individual reductions in refitted importance after adding P6 were "
            + ", ".join(f"{label(row.target)} {value(row)}" for row in attenuation.itertuples())
            + ". These are model-reliance changes on the same pairs.", "",
        ])
    text.extend([
        "", f"For P6 + raw, the joint refit importance minus the sum of the two individual importances was "
        f"{value(selected_joint)}. The machine-readable joint tables also compare the joint removal or perturbation "
        "with each single feature on the same observations. These are descriptive comparisons of model reliance.", "",
        "Adding P6 to the raw-count representation reduced mean absolute standardized coefficients from "
        + " and ".join(f"{focus_coefficients.loc[name, 'controls_raw']:.3f} to "
                       f"{focus_coefficients.loc[name, 'p6_raw']:.3f} for {label(name).lower()}" for name in FOCUS)
        + ". Both coefficients remained positive in all three outer folds.", "",
        "## Word count correlations and density changes", "",
        "| Predictor | Raw Spearman with word count | Density representation Spearman |",
        "| --- | ---: | ---: |",
    ])
    corr = correlation.query("regime=='unrestricted' and level=='signed_pair' and statistic=='spearman' and other_feature==@WORD")
    corr = corr.pivot(index="feature", columns="representation", values="correlation")
    for feature in ("claim_count", "premise_count", *FOCUS):
        text.append(f"| {label(feature)} | {corr.loc[feature,'raw']:+.3f} | {corr.loc[feature,'density']:+.3f} |")
    text.extend([
        "", "The all-feature rank table and paired-change tables retain negative values and compare every shared "
        "predictor across all compatible model configurations. The slope chart shows the leading predictors and "
        "the two normalized counts. Coefficient summaries use training-fold standardization. Word count and timing "
        "use block norms in the stability figure, with their individual basis coefficients retained for reproducibility.", "",
        "## Length-regime sensitivity", "",
        "The same unrestricted outer-fold fits and perturbations are sliced by the recipient pair’s original "
        "length regime. Donors can come from another length regime in the same fold. The stratified results "
        "describe the fitted model’s reliance on these recipient subsets. An association-difference test "
        "between regimes would require a separate design.", "",
        "| Regime | Pairs | Discussions | Configuration | Quality drop | Controls drop | Evidence + reasoning drop |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for regime in REGIMES:
        for model in ("p6_raw", "p6_density"):
            q = findings(drop, model, "argumentative_quality", regime)
            text.append(f"| {REGIMES[regime]} | {q.pairs:,} | {q.discussions:,} | {MODEL_LABELS[model]} | "
                        f"{value(q)} | {value(findings(drop, model, 'family_controls', regime))} | "
                        f"{value(findings(drop, model, 'focus_joint', regime))} |")
    text.extend([
        "", "## Perturbation and attribution checks", "",
        f"Each target was evaluated with {protocol['recipe']['permutation_repeats']} shared seeded perturbations "
        "within outer validation folds. Discussions exchange canonical pair-edge blocks only with discussions "
        "with the same reply topology. Donor orientation is restored to recipient A/B order, so repeated "
        "replies stay coherent across recipient pairs. The same donor maps are used for all targets and comparable models. "
        f"{permutation_audit.fixed_pairs.sum():,} recipient pairs had no topology-compatible donor outside their own discussion. "
        "The mappings are unchanged under A/B reversal, and perturbed probabilities were verified to be complementary. "
        "Feature blocks for word count and timing move all transformed terms together.", "",
        "Block permutation disrupts correlations with retained predictors. It can produce feature combinations "
        "that are rare, and correlated retained features can also mask a predictor’s importance. Grouped permutations "
        "retain within-block relationships. Drop-column comparisons use an independent training-only retune "
        "for each distinct feature set. Exact duplicate refits share predictions. Removing all terms from the "
        "controls-only model gives 0.5 under its frozen zero-intercept design.", "",
        "Intervals resample whole discussions and use the same draws across targets and models. Log loss, Brier score, "
        "and half-credit pair accuracy average each recipient’s loss across the 100 perturbations before resampling. "
        "For nonadditive AUC, the point averages all perturbations and each bootstrap draw uses one shared seeded "
        "repeat so the interval includes perturbation variability. Small subgroup intervals and all post-hoc "
        "comparisons are exploratory.", "",
        "The signed contributions were verified to sum to each original outer-validation logit. The grouped "
        "summary distinguishes the absolute of the net group contribution from the sum of the absolute individual "
        "contributions. The latter can be larger when predictors within a family oppose one another.", "",
        "## Files", "",
        "- [All 35 predictor definitions](feature_definition_audit.parquet), [protocol and fingerprints](protocol.json), "
        "[OOF performance](reference_performance.parquet), [paired model comparisons](reference_paired_performance_changes.parquet), "
        "[hyperparameters](reference_hyperparameters.parquet), "
        "and [ablation inner scores](ablation_inner_scores.parquet)",
        "- [Permutation importance](permutation_importance.parquet), [drop-column importance](drop_column_importance.parquet), "
        "[shared predictor changes after permutation](permutation_shared_predictor_changes.parquet), "
        "and [shared predictor changes after refitting](drop_column_shared_predictor_changes.parquet)",
        "- [Joint permutation contrasts](permutation_evidence_reasoning_joint.parquet), "
        "[joint refit contrasts](drop_column_evidence_reasoning_joint.parquet), "
        "[fold coefficient stability](term_coefficient_stability.parquet), [grouped coefficient norms](coefficient_block_stability.parquet), "
        "and [pair contributions for the inspector](pair_log_odds_contributions.parquet)",
        "- [Contribution averages](contribution_summary.parquet), [correlations](feature_correlations.parquet), "
        "[rankings](feature_importance_rankings.csv), and [shared donor maps](permutation_donor_maps.parquet)",
        "- [Individual ranking](combined_feature_importance_ranking.png), [model heatmap](importance_heatmap.png), "
        "[grouped permutation](grouped_permutation_importance.png), [drop-column forest](grouped_drop_column_forest.png), "
        "and [coefficient stability](coefficient_stability.png)",
        "- [P6–argumentative correlations](p6_argumentative_correlation_heatmap.png), "
        "[word count scatter](importance_vs_word_count_correlation.png), [density slopes](raw_to_density_rank_slope.png), "
        "and [subgroup importance](length_regime_importance.png)", "",
        "To rebuild the training-only artifacts, run these scripts from the repository root.", "",
        "```bash",
        ".venv/bin/python project/llm_argumentative_experiment/scripts/fit_combined_importance.py",
        ".venv/bin/python project/llm_argumentative_experiment/scripts/interpret_combined_importance.py",
        ".venv/bin/python project/llm_argumentative_experiment/scripts/report_combined_importance.py",
        "```", "",
    ])
    # Include representative cancellation values rather than repeating per-term coefficients.
    family_contribution = contrib.query("model=='p6_raw' and regime=='unrestricted' and target in @FAMILIES").set_index(
        ["target", "summary"],
    )
    table = ["| Family | Mean absolute net [95% CI] | Mean sum of absolute feature contributions [95% CI] |",
             "| --- | ---: | ---: |"]
    for family in FAMILIES:
        stats = family_contribution.loc[family].loc[["absolute_net", "sum_absolute_feature_contributions"]]
        axes = [f"{row.mean:.4f} [{row.ci_low:.4f}, {row.ci_high:.4f}]" for row in stats.itertuples()]
        table.append(f"| {label(family)} | " + " | ".join(axes) + " |")
    index = text.index("## Files")
    text[index:index] = [*table, ""]
    (output / "combined_feature_importance_report.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL / "predictive" / OUTPUT_NAME)
    args = parser.parse_args()
    report(args.output, read(args.output, "drop_column_importance"), read(args.output, "permutation_importance"),
           read(args.output, "feature_definition_audit"))
