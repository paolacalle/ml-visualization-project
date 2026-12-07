"""Reproduce training baselines and test three-run Gemini with nested grouped CV."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_predictive_pilot import (
    CONTROLS, IDENTIFIERS, METRICS, P6, REPLY_KEY, input_fingerprint, pair_differences, paired, statistics,
)
from prepare_full_training import EXPERIMENT, FULL, PILOT
from prepare_predictive_pilot import match_training_assignments
from config_loader import load_yaml
from dataset_loader import DEFAULT_PAIRS

CONFIG = EXPERIMENT / "config/predictive_full_gemini.yaml"
BASELINES = ("controls", "p6")
LABELS = {
    "controls": "Length + timing", "p6": "P6",
    "controls_gemini": "Controls + Gemini", "p6_gemini": "P6 + Gemini",
    "controls_gemini_fallback": "Controls + Gemini with fallback",
    "p6_gemini_fallback": "P6 + Gemini with fallback",
}
METRIC_ORDER = ("roc_auc", "pair_accuracy", "log_loss", "brier")


def load_training(run, baseline, config):
    report = json.loads((run / "analysis/coverage_report.json").read_text())
    recipe = json.loads((baseline / "results.json").read_text())
    if not report["complete"] or recipe["split"] != "train" or config["dataset_split"] != "train":
        raise ValueError("The experiment requires complete training-only archives.")
    manifest = pd.read_parquet(run / "prepared/pair_manifest.parquet")
    assignments = match_training_assignments(manifest, pd.read_parquet(DEFAULT_PAIRS)).set_index(
        "pair_id", drop=False,
    )
    archive = pd.read_parquet(baseline / "oof_predictions.parquet").set_index("pair_id", drop=False)
    if (not archive.index.is_unique or set(archive.index) != set(assignments.index)
            or len(assignments) != config["expected_training_pairs"]):
        raise ValueError("The P6 archive and full training manifest must have the same pair IDs.")
    archive = archive.loc[assignments.index]
    pd.testing.assert_frame_equal(archive[IDENTIFIERS], assignments[IDENTIFIERS])
    if set(assignments["fold"]) != set(range(1, paired.FOLDS + 1)):
        raise ValueError("The original outer folds must all be present.")
    size = config["gemini_scheduled_runs"]
    if size != 3 or config["minimum_valid_runs_per_feature_reply"] != 1:
        raise ValueError("This experiment is pinned to the complete 3-run Gemini representation.")
    reply_matrix = pd.read_parquet(run / "analysis" / f"features_gemini_{size}.parquet").set_index(REPLY_KEY)
    if len(reply_matrix.columns) != 25:
        raise ValueError("Expected all 25 Gemini features.")
    gemini = pair_differences(assignments, reply_matrix).add_prefix("gemini__")
    eligible = gemini.notna().all(axis=1)
    if (eligible.sum() != config["expected_gemini_complete_pairs"]
            or eligible.sum() != report["coverage"]["gemini_3"]["pairs_with_complete_vectors"]):
        raise ValueError("Gemini complete-pair coverage differs from the verified export.")
    designs = {"controls": archive[CONTROLS], "p6": archive[recipe["features"]]}
    for name in BASELINES:
        designs[f"{name}_gemini"] = designs[name].join(gemini)
    return assignments, archive, designs, eligible


def exact_baselines(assignments, designs):
    return pd.DataFrame({
        name: paired.evaluate_differences(assignments, designs[name].loc[assignments.index])[0]
        for name in BASELINES
    }, index=assignments.index)


def verify_original(assignments, archive, designs, exact, pilot):
    p6_error = np.abs(exact["p6"] - archive["p6_oof_probability"]).max()
    np.testing.assert_allclose(exact["p6"], archive["p6_oof_probability"], atol=1e-12, rtol=1e-10)
    original = pd.read_parquet(pilot / "predictive/evaluation/oof_predictions.parquet")
    original = original.loc[original["support_threshold"].eq(1) & original["evaluation"].eq("eligible_cohort")]
    original = original.set_index("pair_id", drop=False)
    subset = assignments.loc[original.index]
    pd.testing.assert_frame_equal(subset[IDENTIFIERS], original[IDENTIFIERS])
    controls, _ = paired.evaluate_differences(subset, designs["controls"].loc[subset.index])
    np.testing.assert_allclose(controls, original["A0"], atol=1e-12, rtol=1e-10)
    return {
        "p6_archive_comparison_pairs": len(archive), "p6_max_absolute_error": float(p6_error),
        "controls_archive_comparison_pairs": len(original),
        "controls_max_absolute_error": float(np.max(np.abs(controls - original["A0"].to_numpy()))),
    }


def classifier(config, penalty, c):
    symmetric = config.get("symmetric_pairs", False)
    return make_pipeline(
        StandardScaler(with_mean=not symmetric),
        LogisticRegression(
            solver=config["solver"], l1_ratio=float(penalty == "l1"), C=c, fit_intercept=not symmetric,
            tol=config["tolerance"], max_iter=config["max_iterations"], random_state=config["seed"],
        ),
    )


def fit_classifier(design, train, config, penalty, c):
    model = classifier(config, penalty, c)
    model.fit(design.loc[train.index], train["a_wins"])
    if (model.named_steps["logisticregression"].n_iter_ >= config["max_iterations"]).any():
        raise RuntimeError(f"The {penalty} regression at C={c:g} did not converge.")
    return model


def train_probability(design, train, validation, config, penalty, c):
    model = fit_classifier(design, train, config, penalty, c)
    return model.predict_proba(design.loc[validation.index])[:, 1]


def nested_oof(assignments, designs, config, cohort, *, coefficients=None, partition_designs=None,
               on_outer_fit=None):
    models = list(designs)
    probabilities = pd.DataFrame(index=assignments.index, columns=models, dtype=float)
    inner_rows, choices, split_rows = [], [], []
    candidates = [(penalty, c) for penalty in config["penalties"] for c in config["c_values"]]
    for outer in sorted(assignments["fold"].unique()):
        train = assignments.loc[assignments["fold"].ne(outer)]
        test = assignments.loc[assignments["fold"].eq(outer)]
        if set(train["post_id"]) & set(test["post_id"]):
            raise ValueError(f"Discussion crosses archived outer fold {outer}.")
        cv = StratifiedGroupKFold(n_splits=config["inner_folds"], shuffle=True, random_state=config["seed"])
        partitions = [(train.iloc[fit], train.iloc[val]) for fit, val in cv.split(
            train, train["a_wins"], train["post_id"],
        )]
        for fold, (fit, validation) in enumerate(partitions, 1):
            if set(fit["post_id"]) & set(validation["post_id"]) or set(validation["post_id"]) & set(test["post_id"]):
                raise ValueError("An inner fold leaked an outer evaluation discussion.")
            split_rows.append(validation[["pair_id", "post_id"]].assign(
                cohort=cohort, outer_fold=outer, inner_fold=fold,
            ))
        outer_designs = designs
        inner_designs = [designs] * len(partitions)
        if partition_designs is not None:
            outer_designs = partition_designs(train, test, outer, None)
            inner_designs = [
                partition_designs(fit, validation, outer, fold)
                for fold, (fit, validation) in enumerate(partitions, 1)
            ]
        for name in models:
            design = outer_designs[name].loc[assignments.index]
            if not np.isfinite(design.to_numpy()).all():
                raise ValueError(f"The {cohort} comparison contains a missing feature for {name}.")
            means = {}
            for penalty, c in candidates:
                losses = []
                for fold, (fit, validation) in enumerate(partitions, 1):
                    p = train_probability(inner_designs[fold - 1][name], fit, validation, config, penalty, c)
                    loss = log_loss(validation["a_wins"], p, labels=[0, 1])
                    losses.append(loss)
                    inner_rows.append({
                        "cohort": cohort, "model": name, "outer_fold": outer, "inner_fold": fold,
                        "penalty": penalty, "c": c, "validation_pairs": len(validation), "log_loss": loss,
                    })
                means[penalty, c] = float(np.mean(losses))
            # Stable grid order breaks exact ties, L2 first and smaller C first.
            penalty, c = min(candidates, key=means.__getitem__)
            fitted = fit_classifier(design, train, config, penalty, c)
            test_design = design.loc[test.index]
            probabilities.loc[test.index, name] = fitted.predict_proba(test_design)[:, 1]
            if config.get("symmetric_pairs", False):
                reversed_predictions = fitted.predict_proba(-test_design)[:, 1]
                np.testing.assert_allclose(reversed_predictions + probabilities.loc[test.index, name], 1.0,
                                           atol=1e-12, rtol=0)
            if coefficients is not None and "argumentative" in design:
                index = design.columns.get_loc("argumentative")
                coefficients.append({
                    "cohort": cohort, "model": name, "outer_fold": outer,
                    "standardized_coefficient": fitted.named_steps["logisticregression"].coef_[0, index],
                    "training_feature_sd": fitted.named_steps["standardscaler"].scale_[index],
                    "training_pairs": len(train),
                })
            if on_outer_fit is not None:
                on_outer_fit(name, outer, fitted, outer_designs[name])
            choices.append({
                "cohort": cohort, "model": name, "outer_fold": outer,
                "penalty": penalty, "c": c, "mean_inner_validation_log_loss": means[penalty, c],
                "outer_train_pairs": len(train), "outer_validation_pairs": len(test),
            })
    if not np.isfinite(probabilities.to_numpy()).all():
        raise ValueError("Every eligible pair must receive exactly one finite OOF prediction.")
    return probabilities, pd.DataFrame(inner_rows), pd.DataFrame(choices), pd.concat(split_rows, ignore_index=True)


def compare(assignments, scores, comparisons, *, cohort, method, half_credit_ties=False):
    point, resampled = statistics(assignments, scores.to_numpy().T, half_credit_ties=half_credit_ties)
    low, high = np.quantile(resampled, [0.025, 0.975], axis=0)
    meta = {"cohort": cohort, "method": method, "pairs": len(assignments),
            "discussions": assignments["post_id"].nunique(), "bootstrap_draws": len(resampled)}
    positions = {name: index for index, name in enumerate(scores)}
    metrics = [{
        **meta, "model": name, "metric": metric, "estimate": point[i, j],
        "ci_low": low[i, j], "ci_high": high[i, j],
    } for name, i in positions.items() for j, metric in enumerate(METRICS)]
    differences = []
    for model, reference, comparison in comparisons:
        left, right = positions[model], positions[reference]
        d_low, d_high = np.quantile(resampled[:, left] - resampled[:, right], [0.025, 0.975], axis=0)
        differences.extend({
            **meta, "model": model, "reference": reference, "comparison": comparison, "metric": metric,
            "difference": point[left, j] - point[right, j], "ci_low": d_low[j], "ci_high": d_high[j],
        } for j, metric in enumerate(METRICS))
    predictions = assignments[IDENTIFIERS].join(scores).melt(
        id_vars=IDENTIFIERS, var_name="model", value_name="oof_probability_a_wins",
    ).assign(**meta)
    return metrics, differences, predictions


def write_report(path, metrics, differences, verification, eligible):
    tuned = metrics.pivot(index=["cohort", "method", "model"], columns="metric", values="estimate")
    cohorts = {
        "all_training": "All 3,451 training pairs",
        "gemini_complete": "3,053 Gemini-complete pairs",
        "full_with_fallback": "All 3,451 training pairs, baseline fallback",
    }
    lines = [
        "# Full-training Gemini predictive evaluation", "",
        "The primary comparison is nested-tuned P6 + three-run Gemini versus nested-tuned P6 "
        "on the same 3,053 matched pairs. The A/B assignments and three outer discussion folds "
        "are the original training assignments.", "",
        f"The fixed P6 refit matched {verification['p6_archive_comparison_pairs']:,} archived predictions "
        f"with maximum absolute difference {verification['p6_max_absolute_error']:.3g}. "
        f"The fixed controls recipe reproduced {verification['controls_archive_comparison_pairs']} archived pilot "
        "predictions. Applying it to the full training cohort uses the same length and timing inputs, "
        "fold-wise scaling, and L2 C = 1.", "",
        "Tuned models select L1 or L2 and C from 0.001, 0.01, 0.1, 1, and 10 by the arithmetic mean "
        "of the three inner-validation log losses. Each inner and outer fit scales its own training rows.",
        "", "| Cohort | Configuration | Model | ROC-AUC | Accuracy | Log loss | Brier |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (cohort, method, model), row in tuned.iterrows():
        lines.append(
            f"| {cohorts[cohort]} | {method.replace('_', ' ')} | {LABELS[model]} | "
            f"{row['roc_auc']:.4f} | {row['pair_accuracy']:.2%} | {row['log_loss']:.4f} | {row['brier']:.4f} |"
        )
    lines.extend([
        "", "## Paired performance differences", "",
        "Differences are the Gemini model minus its reference. Lower log loss and Brier scores are better. "
        "Intervals use the same 1,000 discussion bootstrap draws from fixed outer-fold predictions.",
        "", "| Comparison | Δ ROC-AUC | Δ accuracy | Δ log loss | Δ Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for comparison, frame in differences.groupby("comparison", sort=False):
        ordered = frame.set_index("metric").loc[list(METRIC_ORDER)]
        cells = [
            f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"
            for row in ordered.itertuples()
        ]
        lines.append(f"| {comparison.replace('_', ' ').capitalize()} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "## Supplementary baseline fallback", "",
        f"The Gemini model supplies the prediction on {int(eligible.sum()):,} eligible pairs. The matching "
        f"full-cohort baseline supplies the prediction on the other {int((~eligible).sum()):,}. "
        "This compares the coverage-aware prediction policy with a baseline trained on all available "
        "outer training pairs. The primary complete-case comparison uses identical training and scoring "
        "pairs for both models.", "",
        "Inference is conditional on the frozen training design and the out-of-fold fits. The P6 feature "
        "specification came from the prior training analysis. The held-out dataset remains reserved for "
        "confirmation.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, baseline, pilot, config_path, output):
    config = load_yaml(config_path)
    assignments, archive, designs, eligible = load_training(run, baseline, config)
    common = assignments.loc[eligible]
    with threadpool_limits(limits=1):
        original = exact_baselines(assignments, designs)
        verification = verify_original(assignments, archive, designs, original, pilot)
        original_common = exact_baselines(common, designs)
        baseline_designs = {name: designs[name] for name in BASELINES}
        full, full_inner, full_choices, full_splits = nested_oof(
            assignments, baseline_designs, config, "all_training",
        )
        matched, matched_inner, matched_choices, matched_splits = nested_oof(common, designs, config, "gemini_complete")
        fallback = full.copy()
        for name in BASELINES:
            fallback[f"{name}_gemini_fallback"] = full[name]
            fallback.loc[common.index, f"{name}_gemini_fallback"] = matched[f"{name}_gemini"]
        experiments = [
            (assignments, original, [], "all_training", "original_configuration"),
            (common, original_common, [], "gemini_complete", "original_configuration"),
            (assignments, full, [], "all_training", "nested_tuned"),
            (common, matched, [
                ("p6_gemini", "p6", "primary_p6_plus_gemini_vs_p6"),
                ("controls_gemini", "controls", "secondary_controls_plus_gemini_vs_controls"),
            ], "gemini_complete", "nested_tuned"),
            (assignments, fallback, [
                ("p6_gemini_fallback", "p6", "supplementary_p6_fallback"),
                ("controls_gemini_fallback", "controls", "supplementary_controls_fallback"),
            ], "full_with_fallback", "nested_tuned"),
        ]
        metrics, differences, oof = [], [], []
        for rows, scores, comparisons, cohort, method in experiments:
            perf, contrasts, predictions = compare(rows, scores, comparisons, cohort=cohort, method=method)
            predictions["gemini_pair_complete"] = predictions["pair_id"].map(eligible)
            predictions["baseline_fallback_used"] = (
                predictions["model"].str.endswith("_fallback") & ~predictions["gemini_pair_complete"]
            )
            metrics.extend(perf)
            differences.extend(contrasts)
            oof.append(predictions)

    perf, contrasts = pd.DataFrame(metrics), pd.DataFrame(differences)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        tables = {
            "performance": perf, "paired_intervals": contrasts,
            "oof_predictions": pd.concat(oof, ignore_index=True),
            "inner_validation_scores": pd.concat([full_inner, matched_inner], ignore_index=True),
            "selected_hyperparameters": pd.concat([full_choices, matched_choices], ignore_index=True),
            "inner_split_assignments": pd.concat([full_splits, matched_splits], ignore_index=True),
            "gemini_pair_eligibility": assignments[IDENTIFIERS].assign(gemini_pair_complete=eligible),
            "gemini_pair_differences": assignments[IDENTIFIERS].join(designs["p6_gemini"].filter(like="gemini__")),
        }
        for name, frame in tables.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        metadata = {
            "config": config, "scikit_learn_version": sklearn_version, "original_reproduction": verification,
            "outer_folds_full": assignments["fold"].value_counts().sort_index().to_dict(),
            "outer_folds_gemini_complete": common["fold"].value_counts().sort_index().to_dict(),
            "p6_archive_sha256": input_fingerprint(baseline / "oof_predictions.parquet"),
            "gemini_feature_sha256": input_fingerprint(run / "analysis/features_gemini_3.parquet"),
            "training_assignments_sha256": input_fingerprint(DEFAULT_PAIRS),
            "primary_reference": "p6", "primary_model": "p6_gemini",
        }
        (stage / "predictive_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        write_report(stage / "predictive_report.md", perf, contrasts, verification, eligible)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(f"Saved full-training reproduction and Gemini comparison to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.pilot, args.config, args.output or args.run / "predictive/gemini_3")
