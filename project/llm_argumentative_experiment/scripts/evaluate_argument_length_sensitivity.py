"""Test focused argumentative features beyond symmetric flexible length and timing."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

from audit_argumentative_discovery import correlations, reply_linguistics
from evaluate_argumentative_features import load_discovery_inputs
from evaluate_full_gemini import BASELINES, P6, compare, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, input_fingerprint, pair_differences
from prepare_full_training import EXPERIMENT, FULL
from config_loader import load_yaml

CONFIG = EXPERIMENT / "config/predictive_length_sensitivity.yaml"
VARIANTS = ("evidence", "reasoning", "both", "all25")
WORD, TIMING = "word_count", "log1p_reply_delay_minutes"


def variant_columns(focus, columns):
    return dict(zip(VARIANTS, ([focus[0]], [focus[1]], list(focus), list(columns)), strict=True))


def pair_keys(rows):
    return pd.MultiIndex.from_frame(pd.concat([
        rows[["post_id", f"{side}_comment_id"]].rename(columns={"post_id": REPLY_KEY[0], f"{side}_comment_id": REPLY_KEY[1]})
        for side in ("a", "b")
    ], ignore_index=True).drop_duplicates())


def length_cohorts(assignments, replies, complete, recipe):
    keys = [pd.MultiIndex.from_arrays([assignments["post_id"], assignments[f"{side}_comment_id"]])
            for side in ("a", "b")]
    words = np.column_stack([replies[WORD].reindex(index).to_numpy() for index in keys])
    if not np.isfinite(words).all() or (words <= 0).any():
        raise ValueError("The archived word counts must be finite and positive.")
    gap = pd.Series(np.abs(words[:, 0] - words[:, 1]) / words.max(axis=1), index=assignments.index)
    thresholds = [("all_complete", None), *[(f"gap_{round(cut * 100)}", cut) for cut in recipe["maximum_relative_length_gaps"]]]
    cohorts, summaries = {}, []
    for name, cut in thresholds:
        eligible_before_annotation = gap.notna() if cut is None else gap.le(cut)
        selected = assignments.loc[eligible_before_annotation & complete]
        fold_sizes = selected["fold"].value_counts().reindex(sorted(assignments["fold"].unique()), fill_value=0)
        outcomes = selected.groupby("fold")["a_wins"].value_counts().reindex(
            pd.MultiIndex.from_product([fold_sizes.index, [0, 1]]), fill_value=0,
        )
        adequate = (
            len(selected) >= recipe["minimum_eligible_pairs"]
            and fold_sizes.min() >= recipe["minimum_outer_fold_pairs"]
            and outcomes.min() >= recipe["minimum_outer_fold_pairs_per_outcome"]
        )
        summaries.append({
            "cohort": name, "maximum_relative_gap": cut, "training_pairs_before_coverage": int(eligible_before_annotation.sum()),
            "eligible_pairs": len(selected), "eligible_discussions": selected["post_id"].nunique(),
            "coverage": len(selected) / eligible_before_annotation.sum() if eligible_before_annotation.any() else np.nan,
            "minimum_fold_pairs": int(fold_sizes.min()), "minimum_fold_outcome_pairs": int(outcomes.min()),
            "evaluated": adequate,
        })
        if adequate:
            cohorts[name] = selected
    return cohorts, pd.DataFrame(summaries), gap


def correlation_audit(matrices, differences, replies, p6, focus):
    """Return native and exactly overlap-matched correlations at each observation level."""
    corr, mutual, cross = [], [], []
    for level, values, controls in (
        ("reply", matrices, replies),
        ("signed_pair", differences, p6.rename(columns=lambda name: name.removeprefix("a_minus_b_"))),
    ):
        for model, frame in values.items():
            corr.append(correlations(frame[focus], controls, model, level).assign(scope="native"))
        for feature in focus:
            mask = values["gpt"][feature].notna() & values["gemini"][feature].notna()
            for model in values:
                corr.append(correlations(
                    values[model].loc[mask, [feature]], controls.loc[mask], model, level,
                ).assign(scope="matched_annotators"))
            cross.append(correlations(
                values["gemini"].loc[mask, [feature]], values["gpt"].loc[mask, [feature]].add_prefix("gpt__"),
                "gemini_vs_gpt", level,
            ))
        common = values["gemini"][focus].notna().all(axis=1) & values["gpt"][focus].notna().all(axis=1)
        for model, frame in values.items():
            for scope, mask in (("native", frame[focus].notna().all(axis=1)), ("matched_annotators", common)):
                mutual.append(correlations(
                    frame.loc[mask, [focus[0]]], frame.loc[mask, [focus[1]]], model, level,
                ).assign(scope=scope))
    return tuple(pd.concat(rows, ignore_index=True) for rows in (corr, mutual, cross))


def spline(values, recipe):
    return SplineTransformer(
        n_knots=recipe["spline_knots"], degree=recipe["spline_degree"],
        knots="quantile", include_bias=False, extrapolation="linear",
    ).fit(values)


def experiment_design(cohort, base, replies, gemini, recipe, diagnostics, fit_audit):
    """Create model definitions and a factory for fold-local side-level transformations."""
    focus = recipe["focused_features"]
    columns = variant_columns(focus, gemini.columns)
    names = []
    comparisons = []
    for family in BASELINES:
        for control in ("linear", "flexible"):
            reference = f"{family}_{control}"
            names.append(reference)
            for key in columns:
                name = f"{reference}_{key}"
                names.append(name)
                comparisons.append((name, reference, f"{reference}_{key}_incremental"))
                if control == "flexible":
                    residual = f"{name}_residual"
                    names.append(residual)
                    comparisons.extend([
                        (residual, reference, f"{reference}_{key}_residual_incremental"),
                        (residual, name, f"{reference}_{key}_residual_vs_raw"),
                    ])
        comparisons.append((f"{family}_flexible", f"{family}_linear", f"{family}_flexible_vs_linear"))
    if cohort == "all_complete":
        names.extend(f"argumentative_only_{name}" for name in columns)

    def build(train, score, outer_fold, inner_fold):
        rows = pd.concat([train, score])
        fit_keys = pair_keys(train)
        score_keys = pair_keys(score)
        if not fit_keys.intersection(score_keys).empty:
            raise ValueError("A reply crossed the training and scoring partitions.")
        keys = fit_keys.union(score_keys)
        linguistics = replies.reindex(keys)
        features = gemini.reindex(keys)
        if not np.isfinite(features.to_numpy()).all():
            raise ValueError("Fold-local transformations require observed Gemini features.")
        word = np.log1p(linguistics[[WORD]].to_numpy())
        delay = linguistics[[TIMING]].to_numpy()
        training = keys.isin(fit_keys)
        length_spline = spline(word[training], recipe)
        timing_spline = spline(delay[training], recipe)
        length_basis = length_spline.transform(word)
        timing_basis = timing_spline.transform(delay)
        side_nonlinear = pd.DataFrame(
            np.column_stack([length_basis, timing_basis]), index=keys,
            columns=[f"log_length_spline_{i}" for i in range(length_basis.shape[1])]
                    + [f"log_timing_spline_{i}" for i in range(timing_basis.shape[1])],
        )
        fitted = Ridge(alpha=recipe["residual_ridge_alpha"]).fit(length_basis[training], features.to_numpy()[training])
        residuals = features - fitted.predict(length_basis)
        raw_pairs = pair_differences(rows, features).add_prefix("raw__")
        residual_pairs = pair_differences(rows, residuals).add_prefix("residual__")
        spline_pairs = pair_differences(rows, side_nonlinear)

        fit_audit.append({
            "cohort": cohort, "outer_fold": outer_fold, "inner_fold": inner_fold,
            "training_pairs": len(train), "scoring_pairs": len(score),
            "training_replies": len(fit_keys), "scoring_replies": len(score_keys),
            "overlapping_replies": 0,
        })
        if inner_fold is None:
            archived_length = base["controls"].loc[score.index, "a_minus_b_word_count"]
            for variant, reply_values, pair_values, prefix in (
                ("raw", features, raw_pairs, "raw__a_minus_b_"),
                ("residual", residuals, residual_pairs, "residual__a_minus_b_"),
            ):
                for name in focus:
                    diagnostics.extend([
                        {"cohort": cohort, "outer_fold": outer_fold, "level": "reply", "feature": name,
                         "variant": variant, "observations": len(score_keys),
                         "length_spearman": reply_values.loc[score_keys, name].corr(
                             linguistics.loc[score_keys, WORD], method="spearman",
                         )},
                        {"cohort": cohort, "outer_fold": outer_fold, "level": "signed_pair", "feature": name,
                         "variant": variant, "observations": len(score),
                         "length_spearman": pair_values.loc[score.index, f"{prefix}{name}"].corr(
                             archived_length, method="spearman",
                         )},
                    ])

        designs = {}
        for family in BASELINES:
            linear = base[family].loc[rows.index]
            flexible = linear.join(spline_pairs)
            designs[f"{family}_linear"] = linear
            designs[f"{family}_flexible"] = flexible
            for variant, subset in columns.items():
                raw = raw_pairs[[f"raw__a_minus_b_{feature}" for feature in subset]]
                residual = residual_pairs[[f"residual__a_minus_b_{feature}" for feature in subset]]
                designs[f"{family}_linear_{variant}"] = linear.join(raw)
                designs[f"{family}_flexible_{variant}"] = flexible.join(raw)
                designs[f"{family}_flexible_{variant}_residual"] = flexible.join(residual)
        if cohort == "all_complete":
            for name, subset in columns.items():
                designs[f"argumentative_only_{name}"] = raw_pairs[[f"raw__a_minus_b_{feature}" for feature in subset]]
        return designs

    return dict.fromkeys(names), comparisons, build


def write_report(path, coverage, metrics, intervals, corr, mutual):
    lines = [
        "# Length sensitivity and focused Gemini combinations", "",
        "The two focused features were selected from previous training-set results. These are exploratory "
        "comparisons. The flexible baselines keep the original controls or P6 and add differences of "
        "reply-wise cubic spline bases for log length and log reply delay. Residualizers predict each "
        "feature from the log-length spline using unique training replies. Scoring uses A-minus-B "
        "residual differences. Every model uses uncentered scaling and a zero intercept to preserve "
        "the A/B probability complement.", "",
        "The relative word-count gap is the absolute difference divided by the larger word count. "
        "Each length subset is refit and tuned within its own archived outer folds, using the mean of "
        "grouped inner-validation log losses. Intervals use paired discussion bootstrap resampling of "
        "fixed outer-fold predictions.", "",
        "## Coverage", "",
        "| Cohort | Training pairs before annotation coverage | Eligible pairs | Discussions | Coverage | Evaluated |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in coverage.itertuples():
        lines.append(f"| {row.cohort.replace('_', ' ')} | {row.training_pairs_before_coverage:,} | "
                     f"{row.eligible_pairs:,} | {row.eligible_discussions:,} | {row.coverage:.1%} | "
                     f"{'Yes' if row.evaluated else 'No'} |")
    lines.extend([
        "", "## Same-observation word count and timing correlations", "",
        "| Level | Feature | Predictor | Reply or pair count | Gemini Spearman | GPT Spearman |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    matched = corr.query("scope=='matched_annotators' and linguistic_feature in [@WORD,@TIMING]")
    for (level, feature, predictor), frame in matched.groupby(["level", "feature", "linguistic_feature"]):
        row = frame.set_index("model")
        lines.append(f"| {level.replace('_',' ')} | {feature.replace('_',' ')} | "
                     f"{predictor.replace('_',' ')} | {row.loc['gemini','observations']:,} | "
                     f"{row.loc['gemini','spearman_rho']:+.4f} | {row.loc['gpt','spearman_rho']:+.4f} |")
    lines.extend([
        "", "## Mutual correlation between the two focused features", "",
        "These matched observations have both focused features from both annotators.", "",
        "| Level | Annotator | Observations | Pearson | Spearman |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for row in mutual.query("scope == 'matched_annotators'").itertuples():
        lines.append(f"| {row.level.replace('_', ' ')} | {row.model} | {row.observations:,} | "
                     f"{row.pearson_r:+.4f} | {row.spearman_rho:+.4f} |")
    lines.extend([
        "", "The correlation tables include Pearson and Spearman estimates for every P6 predictor, "
        "native-cohort estimates, and direct GPT–Gemini value correlations.", "",
        "## Full eligible cohort", "",
        "| Model | ROC-AUC | Accuracy | Log loss | Brier |", "| --- | ---: | ---: | ---: | ---: |",
    ])
    full = metrics.query("cohort=='all_complete'").pivot(index="model", columns="metric", values="estimate")
    for model, row in full.iterrows():
        lines.append(f"| {model.replace('_',' ')} | {row.roc_auc:.4f} | {row.pair_accuracy:.2%} | "
                     f"{row.log_loss:.4f} | {row.brier:.4f} |")
    lines.extend(["", "## Paired changes versus flexible P6", "",
                  "| Cohort | Augmentation | Δ AUC [95% CI] | Δ accuracy [95% CI] | Δ log loss [95% CI] | Δ Brier [95% CI] |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    p6 = intervals.loc[intervals["reference"].eq("p6_flexible")]
    for (cohort, model), group in p6.groupby(["cohort","model"], sort=False):
        scores = [
            f"{row.difference:+.5f} [{row.ci_low:+.5f}, {row.ci_high:+.5f}]"
            for row in group.set_index("metric").loc[["roc_auc","pair_accuracy","log_loss","brier"]].itertuples()
        ]
        lines.append(f"| {cohort.replace('_',' ')} | {model.removeprefix('p6_flexible_').replace('_',' ')} | "
                     + " | ".join(scores) + " |")
    lines.extend(["", "All comparisons are in the saved interval table, including controls, individual "
                  "features, the combination, all 25 features, and raw-versus-residual contrasts. "
                  "The intervals are pointwise. Residualization and length matching are predictive "
                  "sensitivity checks and do not establish causal independence.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, baseline, config_path, output):
    recipe = load_yaml(config_path)
    if (recipe["dataset_split"] != "train" or recipe["gemini_representation"] != "gemini_3"
            or recipe["focused_features"] != ["evidence_integration", "reasoning_development"]
            or not recipe["symmetric_pairs"]):
        raise ValueError("Expected the symmetric, training-only focused Gemini 3 protocol.")
    model_config = load_yaml(config_path.parent / recipe["model_selection_config"])
    model_config = {**model_config, "solver": recipe["solver"], "symmetric_pairs": True}
    assignments, archive, base, _, matrices, differences = load_discovery_inputs(run, baseline, model_config)
    replies, linguistic_sources = reply_linguistics(assignments, archive, baseline)
    complete = differences["gemini"].notna().all(axis=1)
    cohorts, coverage, gap = length_cohorts(assignments, replies, complete, recipe)
    corr, mutual, cross = correlation_audit(matrices, differences, replies, base["p6"], recipe["focused_features"])
    metrics, deltas, predictions, tuning, inner, splits, diagnostics, fit_audit = [], [], [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for name, cohort in cohorts.items():
            designs, comparisons, build = experiment_design(
                name, base, replies, matrices["gemini"], recipe, diagnostics, fit_audit,
            )
            scores, losses, choices, groups = nested_oof(
                cohort, designs, model_config, name, partition_designs=build,
            )
            measured, change, scored = compare(cohort, scores, comparisons, cohort=name, method="nested_tuned_symmetric")
            metrics.extend(measured)
            deltas.extend(change)
            predictions.append(scored)
            tuning.append(choices)
            inner.append(losses)
            splits.append(groups)
            print(f"Completed {name} with {len(cohort):,} pairs and {len(designs)} nested model designs.", flush=True)
    measured = pd.DataFrame(metrics)
    changes = pd.DataFrame(deltas)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        tables = {
            "coverage": coverage, "correlations": corr, "mutual_feature_correlations": mutual,
            "cross_annotator_correlations": cross, "performance": measured, "paired_intervals": changes,
            "oof_predictions": pd.concat(predictions, ignore_index=True),
            "selected_hyperparameters": pd.concat(tuning, ignore_index=True),
            "inner_validation_scores": pd.concat(inner, ignore_index=True),
            "inner_split_assignments": pd.concat(splits, ignore_index=True),
            "fit_partition_audit": pd.DataFrame(fit_audit), "residualization_diagnostics": pd.DataFrame(diagnostics),
            "pair_eligibility": assignments[IDENTIFIERS].assign(
                relative_word_count_gap=gap, gemini_all25_complete=complete,
                **{name: assignments.index.isin(frame.index) for name, frame in cohorts.items()},
            ),
        }
        for name, table in tables.items():
            table.to_parquet(stage / f"{name}.parquet", index=False)
        sources = [run / "analysis/features_gemini_3.parquet", run / "analysis/features_gpt_1.parquet",
                   baseline / "oof_predictions.parquet", *linguistic_sources]
        metadata = {
            "recipe": recipe, "model_selection": model_config, "scikit_learn_version": sklearn_version,
            "relative_length_gap": "abs(a_words - b_words) / max(a_words,b_words)",
            "selection_note": "Focused features selected in previous training-set discovery",
            "training_pairs": len(assignments), "cohorts": {key: len(frame) for key, frame in cohorts.items()},
            "input_hashes": {str(path): input_fingerprint(path) for path in sources},
        }
        (stage / "predictive_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        write_report(stage / "length_sensitivity_report.md", coverage, measured, changes, corr, mutual)
        for path in stage.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.config, args.output or args.run / "predictive/length_sensitivity")
