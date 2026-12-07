"""Evaluate argumentative features on the frozen pilot A/B assignments and folds."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from prepare_predictive_pilot import EXPERIMENT, MODELS, PILOT, REPRESENTATIONS, REPLY_KEY

LINGUISTIC = EXPERIMENT.parent / "notebooks/linguistic-features"
sys.path[:0] = [str(LINGUISTIC), str(LINGUISTIC / "models")]

import paired_evaluation as paired
from paired_model_comparison import IDENTIFIERS, input_fingerprint
from train_p5_topic_interactions import discussion_weights

from config_loader import load_configs
from feature_aggregator import aggregate, feature_arrays

P6 = paired.DATA / "paired-models/p6_adjusted_linguistic_strategies/20261121T204840655027Z"
CONTROLS = ["a_minus_b_word_count", "a_minus_b_log1p_reply_delay_minutes"]
METRICS = ("pair_accuracy", "roc_auc", "log_loss", "brier")
THRESHOLDS = (1, 2, 3)


def pair_differences(assignments, replies):
    """Compute A minus B in the archived orientation, preserving missing values."""
    if not replies.index.is_unique:
        raise ValueError("Reply feature keys must be unique.")
    sides = [
        pd.MultiIndex.from_arrays([assignments["post_id"], assignments[f"{side}_comment_id"]])
        for side in ("a", "b")
    ]
    if any((replies.index.get_indexer(side) < 0).any() for side in sides):
        raise ValueError("A pair references a reply outside the feature matrix.")
    return pd.DataFrame(
        replies.reindex(sides[0]).to_numpy() - replies.reindex(sides[1]).to_numpy(),
        index=assignments.index,
        columns=[f"a_minus_b_{name}" for name in replies.columns],
    )


def load_inputs(prepared, baseline):
    assignments = pd.read_parquet(prepared / "pair_assignments.parquet").set_index("pair_id", drop=False)
    coverage = pd.read_parquet(prepared / "pair_coverage.parquet").set_index("pair_id")
    recipe = json.loads((baseline / "results.json").read_text())
    if recipe["split"] != "train":
        raise ValueError("Use the archived training P6 baseline.")
    feature_names = recipe["features"]
    archive = pd.read_parquet(baseline / "oof_predictions.parquet", columns=[*IDENTIFIERS, *feature_names])
    archive = archive.set_index("pair_id", drop=False).loc[assignments.index]
    pd.testing.assert_frame_equal(archive[IDENTIFIERS], assignments[IDENTIFIERS])
    pd.testing.assert_series_equal(coverage["fold"], assignments["fold"], check_names=False)
    if (set(assignments["fold"]) != set(range(1, paired.FOLDS + 1))
            or assignments.groupby("post_id")["fold"].nunique().gt(1).any()):
        raise ValueError("The pilot must preserve all three discussion-grouped folds.")
    designs = {
        name: pair_differences(
            assignments, pd.read_parquet(prepared / f"features_{name}.parquet").set_index(REPLY_KEY),
        )
        for name in REPRESENTATIONS
    }
    models = {"A0": archive[CONTROLS], "A1": archive[feature_names], "B0": archive[feature_names]}
    descriptions = {"A0": "Length + timing", "A1": "P6 linguistic baseline", "B0": "P6 linguistic baseline"}
    for index, (name, design) in enumerate(designs.items()):
        for prefix, base, number in (("A", CONTROLS, 2), ("B", feature_names, 1)):
            key = f"{prefix}{number + index}"
            models[key] = archive[base].join(design.add_prefix(f"{name}__"))
            descriptions[key] = f"{descriptions[prefix + '0']} + {name}"
    return assignments, coverage, archive[feature_names], designs, models, descriptions


def fit_oof(assignments, design, fallback=None):
    """Fit on other folds and return one held-out prediction per scored pair."""
    outcome = assignments["a_wins"]
    complete = np.isfinite(design.to_numpy()).all(axis=1)
    if not complete.all() and fallback is None:
        raise ValueError("Missing model inputs require explicit baseline fallback.")
    oof = np.full(len(outcome), np.nan) if fallback is None else fallback.copy()
    coefficients = []
    for fold in range(1, paired.FOLDS + 1):
        validation = assignments["fold"].eq(fold)
        train = ~validation & complete
        scoring = validation & complete
        if outcome[train].nunique() != 2 or not validation.any():
            raise ValueError(f"Fold {fold} lacks a validation pair or two training classes.")
        model = paired.make_paired_classifier().fit(design.loc[train], outcome[train])
        if scoring.any():
            oof[scoring.to_numpy()] = model.predict_proba(design.loc[scoring])[:, 1]
        scaler = model.named_steps["standardscaler"]
        coefficients.append(pd.DataFrame({
            "fold": fold, "feature": design.columns,
            "standardized_coefficient": model.named_steps["logisticregression"].coef_[0],
            "training_mean": scaler.mean_, "training_scale": scaler.scale_,
            "train_pairs": int(train.sum()), "validation_pairs": int(scoring.sum()),
        }))
    if not np.isfinite(oof).all():
        raise ValueError("Every pair must receive one finite out-of-fold probability.")
    return oof, pd.concat(coefficients, ignore_index=True)


def metric_values(outcome, probabilities, weights, *, half_credit_ties=False):
    """Calculate four metrics for each model using the same discussion draws."""
    p = np.asarray(probabilities)
    y = np.asarray(outcome)
    total = weights.sum(axis=1, keepdims=True)
    clip = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    correct = (p >= 0.5) == y
    if half_credit_ties:
        correct = np.where(p == 0.5, 0.5, correct)
    accuracy = weights @ correct.T / total
    log_loss = -(weights @ (y * np.log(clip) + (1 - y) * np.log1p(-clip)).T) / total
    brier = weights @ ((p - y) ** 2).T / total
    auc = np.empty((len(weights), len(p)))
    for index, scores in enumerate(p):
        order = np.argsort(scores, kind="stable")
        sorted_scores = scores[order]
        starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
        # Every positive earns half credit against negatives with the same score.
        ordered_weights = weights[:, order]
        positives = np.add.reduceat(ordered_weights * (y[order] == 1), starts, axis=1)
        negatives = np.add.reduceat(ordered_weights * (y[order] == 0), starts, axis=1)
        credit = (positives * (np.cumsum(negatives, axis=1) - 0.5 * negatives)).sum(axis=1)
        auc[:, index] = credit / (positives.sum(axis=1) * negatives.sum(axis=1))
    return np.stack((accuracy, auc, log_loss, brier), axis=-1)


def statistics(assignments, predictions, *, half_credit_ties=False):
    y = assignments["a_wins"].to_numpy()
    weights = np.array(list(discussion_weights(assignments["post_id"])))
    weights = weights[(weights[:, y == 0].sum(axis=1) > 0) & (weights[:, y == 1].sum(axis=1) > 0)]
    point = metric_values(y, predictions, np.ones((1, len(y))), half_credit_ties=half_credit_ties)[0]
    draws = metric_values(y, predictions, weights, half_credit_ties=half_credit_ties)
    return point, draws


def performance_tables(assignments, predictions):
    names = list(predictions)
    point, draws = statistics(assignments, predictions.to_numpy().T)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    results, comparisons = [], []
    for model_index, name in enumerate(names):
        for metric_index, metric in enumerate(METRICS):
            results.append({
                "model": name, "metric": metric, "estimate": point[model_index, metric_index],
                "ci_low": intervals[0, model_index, metric_index],
                "ci_high": intervals[1, model_index, metric_index], "bootstrap_draws": len(draws),
            })
        references = ["A0"] if name.startswith("A") and name != "A0" else []
        if name.startswith("B") and name != "B0":
            references = ["B0", "A0"]
        for reference in references:
            ref = names.index(reference)
            delta = point[model_index] - point[ref]
            low, high = np.quantile(draws[:, model_index] - draws[:, ref], [0.025, 0.975], axis=0)
            comparisons.extend({
                "model": name, "reference": reference, "metric": metric, "difference": value,
                "ci_low": lo, "ci_high": hi,
            } for metric, value, lo, hi in zip(METRICS, delta, low, high, strict=True))
    return pd.DataFrame(results), pd.DataFrame(comparisons)


def evaluate_support(assignments, coverage, designs):
    predictions, metrics, improvements, coefficients = [], [], [], []
    shared = coverage["common_min_valid_runs"].ge(max(THRESHOLDS))
    fits = {}
    for threshold in THRESHOLDS:
        eligible = coverage["common_min_valid_runs"].ge(threshold)
        cohort = assignments.loc[eligible]
        probs = {}
        for name, design in designs.items():
            # A1 and B0 use identical designs. Fit the baseline once per cohort.
            if name == "B0":
                probs[name] = probs["A1"]
                continue
            probs[name], fitted = fit_oof(cohort, design.loc[eligible])
            if threshold == 1:
                coefficients.append(fitted.assign(model=name))
        fits[threshold] = pd.DataFrame(probs, index=cohort.index)[list(designs)]

    for threshold, fit in fits.items():
        # Threshold 3 supplies the same training data and all-valid means for each
        # fixed-cohort threshold. Its single deterministic fit serves all three.
        modes = {
            "eligible_cohort": fit,
            "eligible_fit_shared_score": fit.loc[shared[fit.index]],
            "shared_cohort": fits[max(THRESHOLDS)],
        }
        for mode, scores in modes.items():
            subset = assignments.loc[scores.index]
            meta = {
                "support_threshold": threshold, "evaluation": mode,
                "evaluation_pairs": len(subset), "evaluation_discussions": subset["post_id"].nunique(),
                "training_cohort_pairs": len(fit) if mode != "shared_cohort" else int(shared.sum()),
            }
            performance, gains = performance_tables(subset, scores)
            metrics.append(performance.assign(**meta))
            improvements.append(gains.assign(**meta))
            predictions.append(subset[IDENTIFIERS].join(scores).assign(**meta))
    return tuple(pd.concat(rows, ignore_index=True) for rows in (metrics, improvements, predictions, coefficients))


def repetition_analysis(pilot, assignments, coverage, baseline):
    configs = load_configs(pilot / "protocol/config")
    features = list(configs["features"]["features"])
    repeats = configs["experiment"]["phases"]["pilot"]["runs_per_model"]
    runs = pd.read_parquet(pilot / "analysis/run_features.parquet")
    reply_index, arrays = feature_arrays(runs, features, MODELS, repeats)
    shared = coverage["gemini_min_valid_runs"].eq(repeats)
    cohorts = {"primary_with_baseline_fallback": assignments, "complete_in_every_run": assignments.loc[shared]}
    references = {name: fit_oof(cohort, baseline.loc[cohort.index])[0] for name, cohort in cohorts.items()}
    subset_rows, aggregate_rows, oof = [], [], []
    subset_mean_draws = {}
    for size in range(1, repeats + 1):
        subsets = list(combinations(range(repeats), size))
        designs = [
            pair_differences(assignments, pd.DataFrame(
                aggregate(arrays["gemini"][:, subset]).mean, index=reply_index, columns=features,
            ))
            for subset in subsets
        ]
        subset_ids = ["+".join(str(slot + 1) for slot in subset) for subset in subsets]
        for name, cohort in cohorts.items():
            base_oof = references[name]
            available, predictions = [], []
            for subset, design in zip(subset_ids, designs, strict=True):
                design = design.loc[cohort.index]
                full = baseline.loc[cohort.index].join(design)
                complete = full.notna().all(axis=1)
                probability, _ = fit_oof(cohort, full, fallback=base_oof)
                predictions.append(probability)
                available.append(int(complete.sum()))
                oof.append(cohort[IDENTIFIERS].assign(
                    evaluation=name, runs=size, run_subset=subset, gemini_available=complete,
                    baseline_oof_probability=base_oof, oof_probability_a_wins=probability,
                ))
            point, draws = statistics(cohort, np.stack([base_oof, *predictions]))
            if size in (3, 5, 7):
                subset_mean_draws[name, size] = (point[1:].mean(axis=0), draws[:, 1:].mean(axis=1))
            for i, metric in enumerate(METRICS):
                measured = point[1:, i]
                resampled = draws[:, 1:, i].mean(axis=1)
                delta = resampled - draws[:, 0, i]
                aggregate_rows.append({
                    "evaluation": name, "runs": size, "subsets": len(subsets),
                    "evaluation_pairs": len(cohort), "metric": metric,
                    "mean_score": measured.mean(), "baseline_score": point[0, i],
                    "min_subset_score": measured.min(), "max_subset_score": measured.max(),
                    "ci_low": np.quantile(resampled, 0.025), "ci_high": np.quantile(resampled, 0.975),
                    "mean_difference": measured.mean() - point[0, i],
                    "difference_ci_low": np.quantile(delta, 0.025),
                    "difference_ci_high": np.quantile(delta, 0.975),
                    "mean_pair_coverage": np.mean(available) / len(cohort),
                    "min_pair_coverage": min(available) / len(cohort),
                    "max_pair_coverage": max(available) / len(cohort),
                })
                subset_rows.extend({
                    "evaluation": name, "runs": size, "run_subset": subset,
                    "evaluation_pairs": len(cohort), "gemini_complete_pairs": count,
                    "metric": metric, "estimate": score,
                } for subset, count, score in zip(subset_ids, available, measured, strict=True))
    contrasts = []
    for name in cohorts:
        for smaller, larger in combinations((3, 5, 7), 2):
            small_point, small_draws = subset_mean_draws[name, smaller]
            large_point, large_draws = subset_mean_draws[name, larger]
            lower, upper = np.quantile(large_draws - small_draws, [0.025, 0.975], axis=0)
            contrasts.extend({
                "evaluation": name, "from_runs": smaller, "to_runs": larger, "metric": metric,
                "difference": change, "ci_low": low, "ci_high": high,
            } for metric, change, low, high in zip(
                METRICS, large_point - small_point, lower, upper, strict=True,
            ))
    return (
        pd.DataFrame(aggregate_rows), pd.DataFrame(subset_rows),
        pd.concat(oof, ignore_index=True), pd.DataFrame(contrasts),
    )


def evaluate(pilot, baseline, output):
    prepared = pilot / "predictive/prepared"
    assignments, coverage, linguistic, differences, designs, names = load_inputs(prepared, baseline)
    eligible = coverage["common_min_valid_runs"].ge(1)
    primary = assignments.loc[eligible]
    selected = pd.read_parquet(prepared / "eligible_pairs.parquet").set_index("pair_id", drop=False)
    pd.testing.assert_frame_equal(primary, selected)
    with threadpool_limits(limits=1):
        metrics, improvements, oof, coefficients = evaluate_support(assignments, coverage, designs)
        repeat, subsets, repeat_oof, repeat_contrasts = repetition_analysis(
            pilot, primary, coverage.loc[eligible], linguistic,
        )
    summary = json.loads((pilot / "execution_summary.json").read_text())
    decision = json.loads((pilot / "analysis/full_extraction_protocol.json").read_text())
    full_inputs = decision["full_unique_training_inputs"]
    cost = {
        model: (float(row["reported_usd"])
                + row["unpriced"] * float(summary["reserve_per_attempt_usd"])) / sum(row["tasks"].values())
        for model, row in summary["models"].items()
    }
    repeat["estimated_full_gemini_usd"] = repeat["runs"] * full_inputs * cost["gemini"]
    recipe = {
        "primary_pairs": len(primary), "primary_discussions": primary["post_id"].nunique(),
        "fold_sizes": primary["fold"].value_counts().sort_index().to_dict(),
        "models": names, "feature_columns": {name: list(frame) for name, frame in designs.items()},
        "baseline_archive": str(baseline),
        "baseline_sha256": input_fingerprint(baseline / "oof_predictions.parquet"),
        "seed": paired.SEED, "regularization_c": 1,
        "minimum_valid_runs": 1, "sensitivity_thresholds": list(THRESHOLDS),
        "aggregation": "mean of all available valid runs",
        "repetition_fallback": "within-fold P6 predictions for pairs lacking a complete Gemini subset",
        "cluster_bootstrap": "same resampled discussions for competing fixed OOF predictions",
        "full_training_inputs": full_inputs, "pilot_cost_per_task_usd": cost,
    }
    coef_summary = coefficients.groupby(["model", "feature"], as_index=False).agg(
        mean_coefficient=("standardized_coefficient", "mean"),
        min_coefficient=("standardized_coefficient", "min"),
        max_coefficient=("standardized_coefficient", "max"),
    )
    coef_summary["sign_consistent_nonzero"] = (
        coef_summary["min_coefficient"].gt(0) | coef_summary["max_coefficient"].lt(0)
    )
    frames = {
        **{f"pair_differences_{name}": assignments[IDENTIFIERS].join(frame)
           for name, frame in {"linguistic_baseline": linguistic, **differences}.items()},
        "performance": metrics, "performance_differences": improvements, "oof_predictions": oof,
        "fold_coefficients": coefficients, "coefficient_summary": coef_summary,
        "repetition_performance": repeat, "repetition_subsets": subsets,
        "repetition_oof_predictions": repeat_oof, "repetition_contrasts": repeat_contrasts,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name, frame in frames.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        (stage / "evaluation_protocol.json").write_text(json.dumps(recipe, indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(output / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.pilot / "predictive/evaluation"
    evaluate(args.pilot, args.baseline, output)
    print(f"Saved predictive evaluation to {output}")


if __name__ == "__main__":
    main()
