"""Render the held-out report, comparison tables, and paired confidence-interval plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_heldout_extraction import HELDOUT
from evaluate_heldout_independent import PRIMARY
from freeze_heldout_models import POLICIES

POLICY_LABELS = dict(zip(POLICIES, ("Gemini complete", "Gemini-first fallback", "Full-cohort fallback"), strict=True))
COHORT_LABELS = {"all": "All eligible", "unique_unordered_pairs": "Deduplicated",
                 "short_short": "Short–Short", "long_long": "Long–Long", "mixed": "Mixed"}
METRICS = {"roc_auc": "ROC-AUC", "pair_accuracy": "Accuracy", "log_loss": "Log loss", "brier": "Brier score"}
HYPOTHESES = {
    ("H10", "H2"): "All features beyond P6",
    ("H9", "H1"): "All features beyond controls",
    ("H7", "H1"): "Quality beyond controls",
    ("H6", "H1"): "Strategies beyond controls",
    ("H4", "H1"): "Counts beyond controls",
    ("H5", "H4"): "Density versus raw counts",
    ("H8", "H9"): "Non-count versus all features",
    ("H11", "H2"): "Compact features beyond P6",
    ("H11", "H10"): "Compact versus full features",
}
MODEL_NAMES = {
    "H0": "Word count", "H1": "Flexible controls", "H2": "Flexible P6",
    "H3": "All argumentative features only", "H4": "Controls + counts", "H5": "Controls + count densities",
    "H6": "Controls + strategies", "H7": "Controls + quality", "H8": "Controls + strategies and quality",
    "H9": "Controls + all argumentative features", "H10": "P6 + all argumentative features",
    "H11": "P6 + evidence integration and reasoning development",
}
COLOR = "#236485"
COLORS = ["#236485", "#b46333", "#487254"]


def values(row, field="difference"):
    return f"{getattr(row, field):+.5f} [{row.ci_low:+.5f}, {row.ci_high:+.5f}]"


def row_for(frame, *, policy=POLICIES[0], cohort="all", model="H10", reference="H2", metric="log_loss"):
    result = frame.loc[frame["policy"].eq(policy) & frame["cohort"].eq(cohort) & frame["metric"].eq(metric)
                       & frame["model"].eq(model) & frame["reference"].eq(reference)]
    if len(result) != 1:
        raise ValueError(f"Expected one contrast {policy} / {cohort} / {model} / {reference} / {metric}.")
    return next(result.itertuples())


def primary_plot(primary, output):
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.6), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        row = next(primary.loc[primary["metric"].eq(metric)].itertuples())
        ax.axvline(0, linestyle="--", linewidth=1, color="#737b84")
        ax.hlines(0, row.ci_low, row.ci_high, color=COLOR, lw=2)
        ax.scatter(row.difference, 0, color=COLOR, s=36, zorder=3)
        bound = max(abs(row.ci_low), abs(row.ci_high)) * 1.13
        ax.set(xlim=(-bound, bound), ylim=(-0.8, 0.8), title=label, yticks=[])
        ax.grid(axis="x", color="#e7ecf1", linewidth=0.7)
        ax.set_xlabel("Higher favors H10" if metric in ("roc_auc", "pair_accuracy") else "Lower favors H10",
                      fontsize=9)
    fig.suptitle("H10 minus H2 on 705 Gemini-complete held-out pairs", fontweight="bold")
    fig.savefig(output / "primary_paired_intervals.png", dpi=170, facecolor="white")
    plt.close(fig)


def forest(output, frame, row_fields, title, filename):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 1.8 + len(row_fields) * .43),
                             sharex=True, sharey=True, layout="constrained")
    for ax, policy, color in zip(axes, POLICIES, COLORS, strict=True):
        ax.axvline(0, linestyle="--", linewidth=1, color="#737b84")
        rows = [row_for(frame, policy=policy, **fields) for _, fields in row_fields]
        axis_y = np.arange(len(rows))
        ax.hlines(axis_y, [row.ci_low for row in rows], [row.ci_high for row in rows], color=color, lw=1.6)
        ax.scatter([row.difference for row in rows], axis_y, color=color, s=26, zorder=3)
        ax.grid(axis="x", color="#e7ecf1", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title(POLICY_LABELS[policy])
        if any("cohort" in fields for _, fields in row_fields):
            limits = [min(frame["ci_low"].min(), 0), max(frame["ci_high"].max(), 0)]
            x_pos = limits[1] * 1.4 if limits[1] else 0.012
            for y, row in zip(axis_y, rows, strict=True):
                ax.text(x_pos, y, f"n={row.pairs}", va="center", ha="right", fontsize=7.5, color="#465867")
    if any("cohort" in fields for _, fields in row_fields):
        axes[0].set_xlim(limits[0] * 1.08, x_pos + (limits[1] - limits[0]) * 0.04)
    axes[0].set_yticks(range(len(row_fields)), [name for name, _ in row_fields])
    axes[0].invert_yaxis()
    fig.suptitle(title, fontweight="bold")
    fig.supxlabel("Candidate minus reference log loss, with 95% paired discussion-bootstrap intervals", fontsize=10)
    fig.savefig(output / filename, dpi=170, facecolor="white")
    plt.close(fig)


def render(run):
    output = run / "evaluation"
    viz = output / "visualization"
    metric = pd.read_parquet(output / "performance.parquet")
    de = pd.read_parquet(output / "paired_intervals.parquet")
    primary = pd.read_parquet(output / "primary_comparison.parquet")
    sizes = pd.read_parquet(output / "cohort_sizes.parquet")
    training = pd.read_parquet(output / "training_vs_heldout.parquet")
    fallback = pd.read_parquet(output / "fallback_summary.parquet")
    annotation = pd.read_parquet(run / "scoring/feature_coverage.parquet")
    disagreement = pd.read_parquet(viz / "disagreement_counts.parquet")
    membership = pd.MultiIndex.from_frame(de[["model", "reference"]]).isin(HYPOTHESES)
    hypotheses = de.loc[membership].copy()
    hypotheses["hypothesis"] = [HYPOTHESES[model, reference] for model, reference
                                 in zip(hypotheses.model, hypotheses.reference, strict=True)]
    for name, frame in {
        "all_model_metrics": metric, "primary_comparison": primary, "hypothesis_comparisons": hypotheses,
        "secondary_comparisons": de.loc[de["analysis_role"].ne("primary")], "training_vs_heldout": training,
        "policy_and_cohort_coverage": sizes, "fallback_summary": fallback, "feature_coverage": annotation,
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    primary_plot(primary, output)
    logloss = de.loc[de["metric"].eq("log_loss")]
    forest(output, logloss.loc[logloss["cohort"].eq("all")],
           [(f"{a} vs {b} · {title}", {"model": a, "reference": b}) for (a, b), title in HYPOTHESES.items()],
           "Prespecified feature-family contrasts across evaluation policies", "hypothesis_paired_intervals.png")
    forest(output, logloss.loc[logloss["model"].eq("H10") & logloss["reference"].eq("H2")],
           [(label, {"cohort": cohort}) for cohort, label in COHORT_LABELS.items()],
           "H10 versus H2 by length regime and deduplication rule", "sensitivity_paired_intervals.png")

    pick = row_for(de)
    quality = row_for(de, model="H7", reference="H1")
    dense = row_for(de, model="H5", reference="H4")
    short = row_for(de, cohort="short_short")
    long = row_for(de, cohort="long_long")
    mixed = row_for(de, cohort="mixed")
    text = [
        "# Independent held-out predictive evaluation", "",
        f"**The primary result was inconclusive.** On {pick.pairs:,} Gemini-complete pairs from "
        f"{pick.discussions:,} discussions, H10 changed log loss relative to H2 by **{values(pick)}**. "
        "The estimate favors H10 slightly. The paired interval includes both improvement and deterioration. "
        "The held-out result does not establish incremental predictive value beyond flexible P6.", "",
        "The frozen 27 pipeline fits and their training inputs passed the integrity checks. Read-only inference "
        "reproduced all 27,348 sealed probabilities before outcomes were joined. Direct comparisons share "
        "the exact pairs within each evaluation cohort. Nominal 95% intervals use 1,000 paired discussion "
        "bootstrap draws. The bootstrap keeps the models fixed and resamples whole discussions. Exact 0.5 "
        "probabilities contribute half credit to accuracy. Secondary and subgroup intervals are exploratory.", "",
        "## Primary comparison", "",
        "| Metric | H2 | H10 | H10 minus H2 [95% CI] |",
        "| --- | ---: | ---: | ---: |",
    ]
    full = metric.loc[metric["policy"].eq(PRIMARY[0]) & metric["cohort"].eq("all")].pivot(
        index="model", columns="metric", values="estimate",
    )
    for key, label in METRICS.items():
        row = row_for(de, metric=key)
        unit = "%" if key == "pair_accuracy" else ".5f"
        first, second = (f"{full.loc[name, key]:.2%}" if unit == "%" else f"{full.loc[name, key]:.5f}"
                         for name in ("H2", "H10"))
        text.append(f"| {label} | {first} | {second} | {values(row)} |")
    text.extend([
        "", "Accuracy differences are shown as fractions. For example, +0.010 equals one percentage point. "
        "Negative differences favor the candidate for log loss and Brier score. Positive differences favor "
        "it for AUC and accuracy.", "",
        "## Coverage and fallback", "",
        "| Policy | Pairs | Discussions | Pair coverage | H10 baseline fallbacks |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in sizes.loc[sizes["cohort"].eq("all")].itertuples():
        used = fallback.loc[fallback.policy.eq(row.policy) & fallback.cohort.eq("all") & fallback.model.eq("H10"),
                            "baseline_fallback_pairs"].item()
        text.append(f"| {POLICY_LABELS[row.policy]} | {row.pairs:,} | {row.discussions:,} | "
                    f"{row.pair_coverage:.1%} | {used:,} |")
    text.extend([
        "", "The Gemini-first policy used GPT for 1,701 observed pair-feature slots across the official cohort. "
        "The full-cohort policy applies the prespecified baseline prediction when a model’s required "
        "argumentative representation is incomplete. The coverage file contains model-level fallback rates "
        "and the feature file contains observed and GPT-fallback counts by feature.", "",
        "## Predefined secondary contrasts", "",
        f"On the Gemini-complete cohort, the log-loss difference for quality added to controls was {values(quality)}. "
        "That nominal secondary interval narrowly excludes zero. Both fallback-policy intervals included zero. "
        f"Density compared with raw counts gave {values(dense)} on Gemini-complete pairs. "
        "Counts and strategies alone added little once the controls were present. The compact representation "
        "had lower point log loss than the full representation under each policy, with all intervals including zero.", "",
        "| Candidate vs reference | Hypothesis | Gemini complete | Gemini-first fallback | Full-cohort fallback |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for (model, reference), label in HYPOTHESES.items():
        vals = [values(row_for(de, policy=policy, model=model, reference=reference)) for policy in POLICIES]
        text.append(f"| {model} vs {reference} | {label} | " + " | ".join(vals) + " |")
    text.extend([
        "", "All cells give paired differences in log loss and nominal 95% intervals. Other metrics and model "
        "performance appear in the complete tables.", "",
        "## Length-regime and deduplication sensitivity", "",
        f"In the primary coverage policy, the short-pair interval was wide ({values(short)}). The Long–Long point "
        f"estimate favored H10 ({values(long)}) while Mixed favored H2 ({values(mixed)}). "
        "The three subgroup intervals included zero. These groups were set by the frozen 100-word threshold.", "",
        "| Policy | Cohort | Pairs | Discussions | H10 minus H2 log loss [95% CI] |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for policy in POLICIES:
        for cohort in ("short_short", "long_long", "mixed", "unique_unordered_pairs"):
            row = row_for(de, policy=policy, cohort=cohort)
            text.append(f"| {POLICY_LABELS[policy]} | {COHORT_LABELS[cohort]} | {row.pairs:,} | {row.discussions:,} | {values(row)} |")
    text.extend([
        "", "Five repeated unordered pairs remain in the official cohort. The deduplicated sensitivity keeps the "
        "first pair ID for each unordered pair and preserves 802 official pairs. The Gemini-complete primary "
        "contrast remains inconclusive after deduplication.", "",
        "## Training CV versus held-out performance", "",
        "| Policy | Model | Training pairs | Held-out pairs | Training AUC | Held-out AUC | Training log loss | Held-out log loss |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for policy in POLICIES:
        for name in ("H2", "H10"):
            t = training.loc[training.policy.eq(policy) & training.model.eq(name)].set_index("metric")
            log, auc = t.loc["log_loss"], t.loc["roc_auc"]
            text.append(f"| {POLICY_LABELS[policy]} | {name} | {log.pairs_training_cv:,} | {log.pairs_heldout:,} | "
                        f"{auc.estimate_training_cv:.5f} | {auc.estimate_heldout:.5f} | "
                        f"{log.estimate_training_cv:.5f} | {log.estimate_heldout:.5f} |")
    flags = disagreement.loc[disagreement.policy.eq(PRIMARY[0]) & disagreement.model.eq("H10")
                             & disagreement.reference.eq("H2")].set_index("correctness_category")["size"]
    text.extend([
        "", "Training estimates use nested out-of-fold predictions under their corresponding policies. "
        "The training and held-out samples are distinct, so these are descriptive comparisons.", "",
        "## Prediction disagreements and visualization data", "",
        f"For H10 versus H2 on the Gemini-complete cohort, "
        f"{flags.get('baseline_incorrect_augmented_correct', 0):,} pairs became correct and "
        f"{flags.get('baseline_correct_augmented_incorrect', 0):,} became incorrect. "
        f"{flags.get('tie_involved', 0):,} involved an exact tie in at least one model. "
        "Tie-involved pairs retain half credit for the tied model and a separate category. Each export retains "
        "the continuous probability change assigned to the actual winner alongside correctness changes.", "",
        "The contribution table decomposes the frozen log odds using the model actually applied to each pair. "
        "Feature contributions describe model predictions. The evidence tables link the selected reply/feature "
        "observations to the frozen extraction IDs, quoted evidence, and argument graph. "
        "Definitions and join keys are recorded in the export manifest.", "",
        "## Deliverables", "",
        "- [Pre-unblinding integrity verification](integrity_before_unblinding.json) and [fixed cohort assignments](evaluation_cohorts_no_labels.parquet)",
        "- [All model metrics](all_model_metrics.csv), [primary comparison](primary_comparison.csv), "
        "[prespecified hypothesis comparisons](hypothesis_comparisons.csv), and [all paired differences](paired_intervals.parquet)",
        "- [Training versus held-out](training_vs_heldout.csv), [coverage and cohort sizes](policy_and_cohort_coverage.csv), "
        "[fallback use](fallback_summary.csv), and [feature coverage](feature_coverage.csv)",
        "- [Length-regime metrics](length_regimes.parquet) and [deduplicated sensitivity metrics](deduplication_sensitivity.parquet)",
        "- [Primary intervals](primary_paired_intervals.png), [hypothesis intervals](hypothesis_paired_intervals.png), "
        "and [sensitivity intervals](sensitivity_paired_intervals.png)",
        "- [Pair-level visualization data](visualization/pairs.parquet), [predictions](visualization/predictions.parquet), "
        "[disagreements](visualization/prediction_disagreement.parquet), and "
        "[visualization export manifest](visualization/manifest.json)",
        "- [Reproducible evaluation notebook](../../../../heldout_predictive_evaluation.ipynb)",
    ])
    (output / "heldout_evaluation_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    render(parser.parse_args().run)
