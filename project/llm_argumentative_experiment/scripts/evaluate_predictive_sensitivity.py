"""Run the offline 80/20 predictive sensitivity analysis on the pilot cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from evaluate_predictive_pilot import (
    IDENTIFIERS, METRICS, P6, PILOT, input_fingerprint, load_inputs, paired, statistics,
)
from config_loader import load_configs
from feature_aggregator import feature_arrays
from reliability_analysis import within_model

C_VALUES = (0.001, 0.01, 0.1, 1.0)
INNER_FOLDS = 3
RELIABILITY = {
    "minimum_valid_annotation_fraction": 0.8,
    "minimum_comparable_run_pairs": 100,
    "minimum_binary_positive_agreement": 0.7,
    "minimum_binary_observations_per_value": 20,
    "minimum_ordinal_weighted_agreement": 0.75,
    "maximum_count_mean_absolute_difference": 1.0,
}
LABELS = {
    "controls": "Length + timing",
    "p6": "P6",
    "controls_gemini": "Controls + Gemini",
    "p6_gemini": "P6 + Gemini",
    "controls_reduced": "Controls + reduced Gemini",
    "p6_reduced": "P6 + reduced Gemini",
}
COMPARATORS = (
    ("controls_gemini", "controls", "incremental"),
    ("p6_gemini", "p6", "incremental"),
    ("controls_reduced", "controls", "incremental"),
    ("p6_reduced", "p6", "incremental"),
    ("controls_reduced", "controls_gemini", "reduced_minus_full"),
    ("p6_reduced", "p6_gemini", "reduced_minus_full"),
)


def select_gemini(runs, features, repeats, discussions):
    """Select using only Gemini annotations from the supplied training discussions."""
    sample = runs.loc[runs["discussion_id"].isin(discussions)]
    # Deliberately consume identifiers and annotations only. Outcome columns are absent.
    replies, arrays = feature_arrays(sample, list(features), ["gemini"], repeats)
    agreement, prevalence, _ = within_model(replies, arrays, features)
    scores = agreement.merge(prevalence, on=["model_name", "feature", "feature_type"])
    scores["valid_fraction"] = scores["valid_annotations"] / scores["planned_annotations"]
    scores["meets_coverage"] = (
        scores["valid_fraction"].ge(RELIABILITY["minimum_valid_annotation_fraction"])
        & scores["comparable"].ge(RELIABILITY["minimum_comparable_run_pairs"])
    )
    binary = (
        scores["positive_agreement"].ge(RELIABILITY["minimum_binary_positive_agreement"])
        & scores["nonzero_annotations"].ge(RELIABILITY["minimum_binary_observations_per_value"])
        & (scores["valid_annotations"] - scores["nonzero_annotations"]).ge(
            RELIABILITY["minimum_binary_observations_per_value"]
        )
    )
    ordinal = scores["weighted_agreement"].ge(RELIABILITY["minimum_ordinal_weighted_agreement"])
    count = scores["mean_absolute_difference"].le(RELIABILITY["maximum_count_mean_absolute_difference"])
    scores["meets_type_rule"] = (
        (scores["feature_type"].eq("binary") & binary)
        | (scores["feature_type"].eq("ordinal") & ordinal)
        | (scores["feature_type"].eq("count") & count)
    )
    scores["selected"] = scores["meets_coverage"] & scores["meets_type_rule"]
    return scores


def model_designs(models, gemini, selected):
    reduced = gemini[[f"a_minus_b_{feature}" for feature in selected]].add_prefix("gemini__")
    if reduced.empty:
        raise ValueError("No Gemini features met the predefined training-split reliability rules.")
    return {
        "controls": models["A0"],
        "p6": models["B0"],
        "controls_gemini": models["A3"],
        "p6_gemini": models["B2"],
        "controls_reduced": models["A0"].join(reduced),
        "p6_reduced": models["B0"].join(reduced),
    }


def probability(design, train, score, c):
    x_train = design.loc[train.index]
    x_score = design.loc[score.index]
    if not np.isfinite(x_train.to_numpy()).all() or not np.isfinite(x_score.to_numpy()).all():
        raise ValueError("Every modeling input must be observed on the complete common cohort.")
    classifier = paired.make_paired_classifier().set_params(logisticregression__C=c)
    classifier.fit(x_train, train["a_wins"])
    return classifier.predict_proba(x_score)[:, 1]


def inner_search(train, models, gemini, runs, features, repeats):
    scores, results, selections, folds = [], [], [], []
    cv = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=paired.SEED)
    for fold, (fit_index, val_index) in enumerate(cv.split(train, train["a_wins"], train["post_id"]), 1):
        fit, val = train.iloc[fit_index], train.iloc[val_index]
        selection = select_gemini(runs, features, repeats, fit["post_id"])
        designs = model_designs(models, gemini, selection.loc[selection["selected"], "feature"])
        selections.append(selection.assign(scope=f"inner_{fold}", training_discussions=fit["post_id"].nunique()))
        folds.append(val[["pair_id", "post_id"]].assign(inner_fold=fold))
        for model, design in designs.items():
            for c in C_VALUES:
                p = probability(design, fit, val, c)
                loss = log_loss(val["a_wins"], p, labels=[0, 1])
                scores.append({
                    "model": model, "c": c, "inner_fold": fold,
                    "validation_pairs": len(val), "log_loss": loss,
                })
                results.append(pd.DataFrame({
                    "pair_id": val["pair_id"], "inner_fold": fold, "model": model, "c": c,
                    "probability_a_wins": p,
                }))
    per_fold = pd.DataFrame(scores)
    inner_oof = pd.concat(results, ignore_index=True)
    # Average over validation pairs, so each pair has equal weight in C selection.
    losses = per_fold.assign(weighted_loss=per_fold["log_loss"] * per_fold["validation_pairs"])
    totals = losses.groupby(["model", "c"], as_index=False)[["weighted_loss", "validation_pairs"]].sum()
    totals["inner_log_loss"] = totals["weighted_loss"] / totals["validation_pairs"]
    best = totals.sort_values(["inner_log_loss", "c"]).drop_duplicates("model").set_index("model")["c"]
    totals["selected"] = totals["c"].eq(totals["model"].map(best))
    return best, per_fold, totals, inner_oof, pd.concat(selections), pd.concat(folds)


def summarize(test, grid, best):
    point, bootstrap = statistics(test, np.stack(list(grid.values())))
    positions = {key: i for i, key in enumerate(grid)}
    lows, highs = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    metrics = []
    for (model, c), i in positions.items():
        for j, metric in enumerate(METRICS):
            metrics.append({
                "model": model, "c": c, "selected": c == best[model], "metric": metric,
                "estimate": point[i, j], "ci_low": lows[i, j], "ci_high": highs[i, j],
                "bootstrap_draws": len(bootstrap),
            })

    comparisons = [
        (comparison, model, best[model], reference, best[reference], "inner_selected")
        for model, reference, comparison in COMPARATORS
    ]
    comparisons.extend(
        (comparison, model, c, reference, c, "fixed_c")
        for model, reference, comparison in COMPARATORS for c in C_VALUES
    )
    comparisons.extend(
        ("stronger_regularization", model, c, model, 1.0, "fixed_c")
        for model in LABELS for c in C_VALUES if c < 1.0
    )
    differences = []
    for comparison, model, c, reference, reference_c, mode in comparisons:
        left, right = positions[model, c], positions[reference, reference_c]
        low, high = np.quantile(bootstrap[:, left] - bootstrap[:, right], [0.025, 0.975], axis=0)
        differences.extend({
            "comparison": comparison, "mode": mode, "model": model, "c": c,
            "reference": reference, "reference_c": reference_c, "metric": metric,
            "difference": delta, "ci_low": lo, "ci_high": hi,
            "bootstrap_draws": len(bootstrap),
        } for metric, delta, lo, hi in zip(METRICS, point[left] - point[right], low, high, strict=True))
    return pd.DataFrame(metrics), pd.DataFrame(differences)


def render_report(protocol, metrics, differences):
    tuned = metrics.loc[metrics["selected"]].pivot(index=["model", "c"], columns="metric", values="estimate")
    lines = [
        "# Offline predictive sensitivity", "",
        f"The grouped 80/20 split used **{protocol['train_pairs']} training pairs** "
        f"and **{protocol['test_pairs']} evaluation pairs** from the 90-pair common pilot cohort. "
        "The original A/B assignments were retained. Regularization was chosen by pooled "
        "inner-validation log loss across three discussion-grouped splits of the training portion. "
        "Scaling and Gemini reliability screening were fit inside each training split.", "",
        "## Evaluation by inner-selected C", "",
        "| Model | C | ROC-AUC | Pair accuracy | Log loss | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, label in LABELS.items():
        c, row = next(iter(tuned.loc[model].iterrows()))
        lines.append(
            f"| {label} | {c:g} | {row['roc_auc']:.3f} | {row['pair_accuracy']:.1%} | "
            f"{row['log_loss']:.3f} | {row['brier']:.3f} |"
        )
    lines.extend([
        "", "## Gemini contrasts at inner-selected C", "",
        "| Contrast | Δ ROC-AUC [95% interval] | Δ accuracy [95% interval] | Δ log loss [95% interval] | Δ Brier [95% interval] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    selected = differences.loc[differences["mode"].eq("inner_selected")]
    for (model, reference), rows in selected.groupby(["model", "reference"], sort=False):
        estimates = rows.set_index("metric")
        fields = [
            f"{row.difference:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]"
            for row in estimates.loc[["roc_auc", "pair_accuracy", "log_loss", "brier"]].itertuples()
        ]
        lines.append(f"| {LABELS[model]} vs {LABELS[reference]} | " + " | ".join(fields) + " |")
    lines.extend([
        "", "## Inner-selected regularization versus C = 1", "",
        "| Model | Selected C | Δ ROC-AUC [95% interval] | Δ accuracy [95% interval] | Δ log loss [95% interval] | Δ Brier [95% interval] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    stronger = differences.loc[differences["comparison"].eq("stronger_regularization")]
    for model, c in protocol["selected_c"].items():
        matched = stronger.loc[stronger["model"].eq(model) & stronger["c"].eq(c)].set_index("metric")
        if matched.empty:
            continue
        intervals = [
            f"{row.difference:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]"
            for row in matched.loc[["roc_auc", "pair_accuracy", "log_loss", "brier"]].itertuples()
        ]
        lines.append(f"| {LABELS[model]} | {c:g} | " + " | ".join(intervals) + " |")
    lines.extend([
        "", "## Fixed regularization grid", "",
        "| Model | C | ROC-AUC | Pair accuracy | Log loss | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    grid = metrics.pivot(index=["model", "c"], columns="metric", values="estimate")
    for model, label in LABELS.items():
        for c, row in grid.loc[model].iterrows():
            lines.append(
                f"| {label} | {c:g} | {row['roc_auc']:.3f} | {row['pair_accuracy']:.1%} | "
                f"{row['log_loss']:.3f} | {row['brier']:.3f} |"
            )
    chosen = ", ".join(name.replace("_", " ") for name in protocol["outer_selected_gemini_features"])
    lines.extend([
        "", "## Outcome-free Gemini screening", "",
        f"The outer training split retained {len(protocol['outer_selected_gemini_features'])} Gemini features "
        f"({chosen}). Each feature needed at least 80% valid annotations and 100 comparable run pairs. "
        "Binary features also needed at least 0.70 positive agreement and 20 observations of each value. "
        "Ordinal features needed at least 0.75 weighted agreement. Counts needed mean absolute "
        "distance at most one. Screening was repeated using only the annotations from each inner training split.",
        "", "Paired percentile intervals resample evaluation discussions using the same draws for competing models. "
        "They are conditional on the fits and unadjusted for multiple comparisons. Fixed-grid results are "
        "exploratory. Repeated inspection of the 18 evaluation pairs would further weaken confirmatory claims.",
        "", "Lower log loss and Brier score indicate better probability predictions. Full interval tables "
        "include each fixed C versus C = 1 and reduced versus full Gemini at the same C.", "",
    ])
    return "\n".join(lines)


def evaluate(pilot, baseline, output):
    prepared = pilot / "predictive/prepared"
    assignments, coverage, _, reply_diffs, models, _ = load_inputs(prepared, baseline)
    cohort = assignments.loc[coverage["common_min_valid_runs"].ge(1)].sort_index()
    selected = pd.read_parquet(prepared / "eligible_pairs.parquet").set_index("pair_id", drop=False).sort_index()
    pd.testing.assert_frame_equal(cohort, selected)
    if len(cohort) != 90 or cohort["post_id"].nunique() != 89:
        raise ValueError("Expected the approved 90 pairs across 89 discussions.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=paired.SEED)
    fit_indices, test_indices = next(splitter.split(cohort, groups=cohort["post_id"]))
    train, test = cohort.iloc[fit_indices], cohort.iloc[test_indices]
    if train["a_wins"].nunique() != 2 or test["a_wins"].nunique() != 2:
        raise ValueError("Both pilot partitions must contain both outcomes.")

    configs = load_configs(pilot / "protocol/config")
    features = configs["features"]["features"]
    repeats = configs["experiment"]["phases"]["pilot"]["runs_per_model"]
    source = pd.read_parquet(
        pilot / "analysis/run_features.parquet",
        columns=["discussion_id", "reply_id", "model_name", "run_number", *features],
    )
    gemini_runs = source.loc[source["model_name"].eq("gemini")]
    gemini = reply_diffs["gemini"]
    with threadpool_limits(limits=1):
        best, fold_losses, inner_losses, inner_oof, inner_screening, inner_folds = inner_search(
            train, models, gemini, gemini_runs, features, repeats,
        )
        outer_screening = select_gemini(gemini_runs, features, repeats, train["post_id"])
        outer_selected = outer_screening.loc[outer_screening["selected"], "feature"].tolist()
        designs = model_designs(models, gemini, outer_selected)
        grid = {
            (model, c): probability(design, train, test, c)
            for model, design in designs.items() for c in C_VALUES
        }
        metrics, differences = summarize(test, grid, best)
    predictions = pd.concat([
        test[IDENTIFIERS].rename(columns={"fold": "archived_fold"}).assign(
            model=model, c=c, selected=c == best[model], probability_a_wins=p,
        ) for (model, c), p in grid.items()
    ], ignore_index=True)
    split = cohort[IDENTIFIERS].rename(columns={"fold": "archived_fold"}).assign(
        partition=np.where(cohort.index.isin(test.index), "evaluation", "training"),
        inner_fold=cohort["pair_id"].map(inner_folds.set_index("pair_id")["inner_fold"]).astype("Int64"),
    )
    protocol = {
        "source_split": "train", "min_valid_runs_per_feature_reply_model": 1,
        "aggregation": "mean of all valid pilot annotations",
        "seed": paired.SEED, "outer_split": "one discussion-grouped 80/20 split",
        "train_pairs": len(train), "test_pairs": len(test),
        "train_discussions": train["post_id"].nunique(), "test_discussions": test["post_id"].nunique(),
        "inner_folds": INNER_FOLDS, "selection_metric": "pooled inner-validation log loss",
        "c_values": list(C_VALUES), "selected_c": best.to_dict(),
        "reliability_criteria": RELIABILITY, "outer_selected_gemini_features": outer_selected,
        "baseline_input": str(baseline), "baseline_sha256": input_fingerprint(baseline / "oof_predictions.parquet"),
    }
    frames = {
        "split_assignments": split, "inner_fold_losses": fold_losses,
        "inner_grid_selection": inner_losses, "inner_oof_predictions": inner_oof,
        "feature_screening": pd.concat([
            inner_screening,
            outer_screening.assign(scope="outer_train", training_discussions=train["post_id"].nunique()),
        ], ignore_index=True),
        "test_predictions": predictions, "test_metrics": metrics, "paired_bootstrap_intervals": differences,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        for name, frame in frames.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        (stage / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        (stage / "sensitivity_report.md").write_text(render_report(protocol, metrics, differences), encoding="utf-8")
        for path in stage.iterdir():
            path.replace(output / path.name)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.pilot / "predictive/sensitivity_80_20"
    protocol = evaluate(args.pilot, args.baseline, output)
    print(f"Evaluated {protocol['test_pairs']} pilot pairs. Saved results to {output}.")


if __name__ == "__main__":
    main()
