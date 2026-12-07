"""Summarize the completed explicit model grid and freeze candidates for follow-on analysis."""

import argparse
import json
from pathlib import Path

import pandas as pd

from prepare_full_training import FULL
from evaluate_full_gemini import compare
from evaluate_predictive_pilot import IDENTIFIERS


def summarize(output, length_results):
    performance = pd.read_parquet(output / "performance.parquet")
    comparisons = pd.read_parquet(output / "paired_intervals.parquet")
    selected = pd.read_parquet(output / "nested_choices.parquet")
    preferences = pd.read_parquet(output / "annotator_preferences.parquet")
    coefficients = pd.read_parquet(output / "fold_coefficients.parquet")
    provenance = pd.read_parquet(output / "hybrid_provenance.parquet")
    coverage = pd.read_parquet(output / "coverage.parquet")
    keys = ["scope", "baseline", "representation", "outer_fold", "feature"]
    chosen = selected.explode("features").rename(columns={"features": "feature"})
    outer = preferences.loc[preferences.inner_fold.isna(), keys + ["preferred_annotator"]]
    chosen = chosen.merge(outer, on=keys, validate="one_to_one", how="left")
    if chosen["preferred_annotator"].isna().any():
        raise ValueError("A selected feature lacks a fold-local annotation preference.")
    frequency_keys = ["scope", "baseline", "representation", "feature"]
    counts = chosen.groupby(frequency_keys, as_index=False).agg(
        selected_folds=("outer_fold", "nunique"),
        preferred_gpt_folds=("preferred_annotator", lambda values: values.eq("gpt").sum()),
    )
    frequency = outer[frequency_keys].drop_duplicates().merge(
        selected[frequency_keys[:-1]].drop_duplicates(), on=frequency_keys[:-1],
    ).merge(counts, on=frequency_keys, how="left", validate="one_to_one")
    frequency[["selected_folds", "preferred_gpt_folds"]] = (
        frequency[["selected_folds", "preferred_gpt_folds"]].fillna(0).astype(int)
    )
    coeff = coefficients.assign(
        positive=coefficients["standardized_coefficient"].gt(0),
        negative=coefficients["standardized_coefficient"].lt(0),
        zero=coefficients["standardized_coefficient"].eq(0),
    ).groupby(["scope", "model", "feature"], as_index=False).agg(
        selected_folds=("outer_fold", "nunique"), positive_folds=("positive", "sum"),
        negative_folds=("negative", "sum"), zero_folds=("zero", "sum"),
        mean_coefficient=("standardized_coefficient", "mean"),
        min_coefficient=("standardized_coefficient", "min"),
        max_coefficient=("standardized_coefficient", "max"),
    )
    fallback = provenance.assign(gpt_used=provenance["observed_annotator"].eq("gpt"),
                                 missing=provenance["observed_annotator"].isna()).groupby(
        ["scope", "baseline", "representation", "outer_fold", "feature"], as_index=False,
    ).agg(pair_feature_slots=("value", "size"), missing_slots=("missing", "sum"),
          gpt_slots=("gpt_used", "sum"), fallback_slots=("fallback_used", "sum"))
    parsed = performance["model"].str.extract(
        r"^(controls|p6)__(gemini|predictive)__(reliability|incremental|l1|all)_(\d+)$",
    )
    parsed.columns = ["baseline", "representation", "ranking", "feature_count"]
    curve = performance.join(parsed).dropna(subset="ranking")
    full = curve.loc[curve["ranking"].eq("all")]
    curve = pd.concat([curve.loc[curve["ranking"].ne("all")], *[
        full.assign(ranking=method) for method in ("reliability", "incremental", "l1")
    ]], ignore_index=True)
    curve["feature_count"] = curve["feature_count"].astype(int)
    by_coverage = coverage.merge(performance.loc[performance["cohort"].eq("full_fallback")], on="model")
    for name, frame in {
        "nested_selected_features_and_annotators": chosen, "feature_selection_frequency": frequency,
        "coefficient_stability": coeff, "annotator_usage_by_fold": fallback,
        "feature_count_curve": curve, "coverage_performance": by_coverage,
    }.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)

    primary = selected.query("scope=='gemini_native' and baseline=='p6'").sort_values("outer_fold")
    primary = primary.assign(features=primary["features"].map(list))
    decision = {
        "primary_explicit": "P6 plus all 25 Gemini features",
        "compact_sensitivity": "P6 plus fold-local nested-selected Gemini features",
        "coverage_policy": "Gemini-first GPT fallback with corresponding P6 prediction fallback",
        "exploratory_fixed_comparator": ["evidence_integration", "reasoning_development"],
        "compact_outer_choices": primary.to_dict("records"),
        "evidence_scope": "Training-only cross-validation, with the fixed two-feature comparator exploratory",
    }
    (output / "explicit_candidates.json").write_text(json.dumps(decision, indent=2) + "\n")
    heading = "\n## Direct comparisons for the finalized representations"
    report = output / "final_explicit_report.md"
    original = report.read_text().split(heading, 1)[0].rstrip()
    labels = [
        ("gemini_native", "controls__gemini__all_25", "controls__baseline__none_0"),
        ("gemini_native", "controls__gemini__nested", "controls__gemini__all_25"),
        ("gemini_native", "p6__gemini__all_25", "p6__baseline__none_0"),
        ("gemini_native", "p6__gemini__nested", "p6__gemini__all_25"),
        ("gemini_native", "p6__gemini__nested", "p6__gemini__fixed_2"),
        ("gemini_native", "p6__gemini__fixed_2", "p6__gemini__all_25"),
        ("hybrid_common", "p6__predictive__nested", "p6__gemini__nested"),
        ("hybrid_common", "p6__predictive__all_25", "p6__gemini__all_25"),
        ("full_fallback", "p6__gemini_first__all_25", "p6__gemini__all_25"),
        ("full_fallback", "p6__predictive__all_25", "p6__gemini_first__all_25"),
        ("full_fallback", "p6__predictive__nested", "p6__gemini__nested"),
    ]
    lines = [
        heading.lstrip(), "", "| Cohort | Candidate | Reference | Δ ROC-AUC [95% CI] | Δ log loss [95% CI] |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    def name(value):
        return value.replace("__", " · ").replace("_", " ")
    for cohort, model, reference in labels:
        block = comparisons.loc[
            comparisons.cohort.eq(cohort) & comparisons.model.eq(model) & comparisons.reference.eq(reference)
        ]
        if block.empty:
            predictions = pd.read_parquet(output / "oof_predictions.parquet")
            candidates = predictions.loc[predictions.cohort.eq(cohort) & predictions.model.isin([model, reference])]
            wide = candidates.pivot(index="pair_id", columns="model", values="oof_probability_a_wins")
            observations = candidates[IDENTIFIERS].drop_duplicates().set_index("pair_id", drop=False).loc[wide.index]
            _, extra, _ = compare(observations, wide, [(model, reference, "direct_representation")],
                                  cohort=cohort, method="nested_tuned")
            block = pd.DataFrame(extra)
            comparisons = pd.concat([comparisons, block], ignore_index=True)
            comparisons.to_parquet(output / "paired_intervals.parquet", index=False)
        block = block.drop_duplicates("metric").set_index("metric").loc[["roc_auc", "log_loss"]]
        vals = [f"{r.difference:+.5f} [{r.ci_low:+.5f}, {r.ci_high:+.5f}]" for r in block.itertuples()]
        lines.append(f"| {cohort.replace('_',' ')} | {name(model)} | {name(reference)} | " + " | ".join(vals) + " |")
    lines.extend([
        "", "The all-25 Gemini representation is the primary explicit candidate. The nested "
        "procedure remains a compact sensitivity comparator with fold-specific features. "
        "Gemini-first GPT fallback is the coverage policy. The fixed evidence-integration "
        "and reasoning-development pair remains an exploratory comparator.", "",
    ])
    length = pd.read_parquet(length_results / "paired_intervals.parquet")
    length = length.loc[length.model.eq("p6_flexible_both") & length.cohort.str.startswith("gap_")]
    lines.extend([
        "## Exploratory length-matched sensitivity", "",
        "The fixed two-feature representation had mixed results across the archived "
        "word-count match thresholds. The 10% subset had lower AUC and higher log loss.", "",
        "| Maximum relative word-count gap | Pairs | Δ ROC-AUC [95% CI] | Δ log loss [95% CI] |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for gap in [5, 10, 20, 30]:
        block = length.loc[length.cohort.eq(f"gap_{gap}")].set_index("metric").loc[["roc_auc", "log_loss"]]
        vals = [f"{r.difference:+.5f} [{r.ci_low:+.5f}, {r.ci_high:+.5f}]" for r in block.itertuples()]
        lines.append(f"| {gap}% | {block.iloc[0].pairs:,} | " + " | ".join(vals) + " |")
    lines.extend([
        "",
        "The previous [length sensitivity report](../length_sensitivity/length_sensitivity_report.md) "
        "includes both baselines, all metrics, and training-only length residualization.", "",
        "## Reproducible outputs", "",
        "- [Fold selections and annotators](nested_selected_features_and_annotators.parquet) and "
        "[selection frequencies for all candidates](feature_selection_frequency.parquet)",
        "- [Feature count and performance](feature_count_vs_performance.png) and "
        "[coverage and performance](coverage_vs_performance.png)",
        "- [Selection by outer fold](feature_and_annotator_selection.png) and "
        "[coefficient stability](nested_coefficient_stability.png)",
        "- [Performance metrics](performance.parquet), [paired intervals](paired_intervals.parquet), "
        "[out-of-fold predictions](oof_predictions.parquet), and [full feature provenance](hybrid_provenance.parquet)",
        "- [Frozen representation candidates](explicit_candidates.json)", "",
    ])
    report.write_text(original + "\n\n" + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL / "predictive/final_explicit")
    parser.add_argument("--length-results", type=Path, default=FULL / "predictive/length_sensitivity")
    args = parser.parse_args()
    summarize(args.output, args.length_results)
