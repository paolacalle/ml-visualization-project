"""Compare frozen Gemini run prefixes and matched single-run annotators offline."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from evaluate_full_gemini import P6, compare, load_training, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, input_fingerprint, pair_differences
from config_loader import load_yaml
from feature_aggregator import aggregate, feature_arrays
from prepare_full_training import EXPERIMENT, FULL, RUNS, load_protocol

CONFIG = EXPERIMENT / "config/predictive_repetition_annotators.yaml"
REPRESENTATIONS = ("gemini_1", "gemini_2", "gemini_3", "gpt_1")
LABELS = {
    "p6": "P6", "gemini_1": "P6 + Gemini 1", "gemini_2": "P6 + Gemini 2",
    "gemini_3": "P6 + Gemini 3", "gpt_1": "P6 + GPT 1",
}
REPETITION_CONTRASTS = [
    ("gemini_2", "gemini_1", "Gemini 2 vs Gemini 1"),
    ("gemini_3", "gemini_2", "Gemini 3 vs Gemini 2"),
    ("gemini_3", "gemini_1", "Gemini 3 vs Gemini 1"),
]


def load_representations(run, assignments, baseline, recipe):
    configs, _ = load_protocol(run / "protocol")
    names = list(configs["features"]["features"])
    source = run / "analysis/run_features.parquet"
    runs = pd.read_parquet(source, columns=[*REPLY_KEY, "model_name", "run_number", "status", *names])
    if (len(names) != 25 or runs["status"].eq("pending").any()
            or runs.loc[runs["status"].ne("success"), names].notna().any().any()):
        raise ValueError("The comparison requires a complete export of valid training annotations.")
    matrices = {}
    for model, repeats in RUNS.items():
        replies, arrays = feature_arrays(runs, names, [model], repeats)
        for name in REPRESENTATIONS:
            annotator, count = name.split("_")
            if annotator != model:
                continue
            slots = recipe["scheduled_prefixes"][name]
            if slots != list(range(1, int(count) + 1)) or slots[-1] > repeats:
                raise ValueError(f"Unexpected predetermined prefix for {name}.")
            means = aggregate(arrays[model][:, :len(slots)]).mean
            matrices[name] = pd.DataFrame(means, index=replies, columns=names)
    designs = {"p6": baseline}
    eligibility = pd.DataFrame(index=assignments.index)
    for name, observed in matrices.items():
        exported = pd.read_parquet(run / "analysis" / f"features_{name}.parquet").set_index(REPLY_KEY)
        pd.testing.assert_frame_equal(observed, exported)
        differences = pair_differences(assignments, observed).add_prefix("argumentative__")
        eligibility[name] = differences.notna().all(axis=1)
        designs[name] = baseline.join(differences)
    expectations = recipe["expected_complete_pairs"]
    if eligibility.sum().to_dict() != expectations:
        raise ValueError("The signed pair availability differs from the expected prefix coverage.")
    if (eligibility["gemini_1"] & ~eligibility["gemini_2"]).any() or (
        eligibility["gemini_2"] & ~eligibility["gemini_3"]
    ).any():
        raise ValueError("Gemini coverage must be nested across scheduled prefixes.")
    eligibility["matched_single_run"] = eligibility["gemini_1"] & eligibility["gpt_1"]
    if eligibility["matched_single_run"].sum() != recipe["expected_matched_single_run_pairs"]:
        raise ValueError("The common single-run cohort differs from its verified count.")
    return designs, eligibility


def coverage_counts(assignments, eligible):
    rows = []
    fold_counts = []
    for name in eligible:
        for fold, part in assignments.groupby("fold"):
            selected = part.loc[eligible.loc[part.index, name]]
            fold_counts.append({
                "representation": name, "fold": fold, "eligible_pairs": len(selected),
                "all_pairs": len(part), "eligible_discussions": selected["post_id"].nunique(),
            })
        selected = assignments.loc[eligible[name]]
        rows.append({
            "representation": name, "eligible_pairs": len(selected),
            "ineligible_pairs": len(assignments) - len(selected),
            "discussions": selected["post_id"].nunique(), "coverage": len(selected) / len(assignments),
        })
    return pd.DataFrame(rows), pd.DataFrame(fold_counts)


def obtain_fits(assignments, designs, eligible, model_config):
    fixed = assignments.loc[eligible["gemini_1"]]
    plans = {
        "all_training": (assignments, ("p6",)),
        "fixed_gemini_1": (fixed, ("p6", "gemini_1", "gemini_2", "gemini_3")),
        **{
            f"native_{name}": (assignments.loc[eligible[name]], ("p6", name))
            for name in ("gemini_2", "gemini_3", "gpt_1")
        },
        "matched_single_run": (
            assignments.loc[eligible["matched_single_run"]], ("p6", "gemini_1", "gpt_1"),
        ),
    }
    fits, inner, tuning, splits = {}, [], [], []
    for cohort, (rows, names) in plans.items():
        result, losses, choices, nested_splits = nested_oof(
            rows, {name: designs[name] for name in names}, model_config, cohort,
        )
        fits[cohort] = result
        inner.append(losses)
        tuning.append(choices)
        splits.append(nested_splits)
    return fits, pd.concat(inner, ignore_index=True), pd.concat(tuning, ignore_index=True), pd.concat(
        splits, ignore_index=True,
    )


def against_baseline(models):
    return [(name, "p6", f"{LABELS[name]} vs P6") for name in models]


def evaluate_cohorts(assignments, eligible, fits):
    metrics, differences, predictions = [], [], []
    native_fits = {
        "gemini_1": "fixed_gemini_1",
        **{name: f"native_{name}" for name in ("gemini_2", "gemini_3", "gpt_1")},
    }

    def record(scores, cohort, contrasts, fitted_on, fallback=False):
        rows = assignments.loc[scores.index]
        perf, paired_differences, oof = compare(
            rows, scores, contrasts, cohort=cohort, method="nested_tuned",
        )
        oof["model_fit_cohort"] = oof["model"].map(fitted_on)
        oof["baseline_fallback_used"] = False
        if fallback:
            for model in REPRESENTATIONS:
                missing = oof["model"].eq(model) & ~oof["pair_id"].map(eligible[model])
                oof.loc[missing, "baseline_fallback_used"] = True
                oof.loc[missing, "model_fit_cohort"] = "all_training"
        metrics.extend(perf)
        differences.extend(paired_differences)
        predictions.append(oof)

    fixed = fits["fixed_gemini_1"]
    record(fixed, "fixed_gemini_1",
           [*REPETITION_CONTRASTS, *against_baseline(REPRESENTATIONS[:3])],
           dict.fromkeys(fixed.columns, "fixed_gemini_1"))
    for model, fit_cohort in native_fits.items():
        scores = fits[fit_cohort][["p6", model]]
        record(scores, f"native_{model}", against_baseline([model]), dict.fromkeys(scores.columns, fit_cohort))
    matched = fits["matched_single_run"]
    record(matched, "matched_single_run", [
        ("gemini_1", "gpt_1", "Gemini 1 vs GPT 1"), *against_baseline(("gemini_1", "gpt_1")),
    ], dict.fromkeys(matched.columns, "matched_single_run"))

    fallback = fits["all_training"].copy()
    for model, cohort in native_fits.items():
        scores = fits[cohort]
        fallback[model] = fallback["p6"]
        fallback.loc[scores.index, model] = scores[model]
    record(fallback, "full_with_p6_fallback", [
        *REPETITION_CONTRASTS, ("gemini_1", "gpt_1", "Gemini 1 vs GPT 1"), *against_baseline(REPRESENTATIONS),
    ], {"p6": "all_training", **native_fits}, fallback=True)
    return pd.DataFrame(metrics), pd.DataFrame(differences), pd.concat(predictions, ignore_index=True)


def report(path, coverage, metrics, contrasts):
    lines = [
        "# Gemini run prefixes and matched single-run annotators", "",
        "The primary repetition comparison uses the fixed 2,623 pairs complete at Gemini run 1. "
        "The annotator comparison uses the 1,584 pairs complete with both single-run models. "
        "Fit and evaluation observations are identical within each of these comparisons.", "",
        "Each model refits P6 on its cohort. Penalty and C are selected by mean inner-validation "
        "log loss, with scaling fit inside each training partition and the three archived discussion "
        "folds preserved for outer evaluation. Gemini uses scheduled slots 1, 1–2, and 1–3. "
        "A later successful slot cannot replace an earlier failed slot in a shorter prefix.", "",
        "## Coverage", "",
        "| Representation | Complete training pairs | Pair coverage |",
        "| --- | ---: | ---: |",
    ]
    for row in coverage.itertuples():
        lines.append(f"| {row.representation.replace('_', ' ')} | {row.eligible_pairs:,} | {row.coverage:.1%} |")
    lines.extend([
        "", "## Out-of-fold performance", "",
        "| Cohort | Pairs | Model | ROC-AUC | Accuracy | Log loss | Brier |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    labels = {
        "fixed_gemini_1": "Fixed Gemini 1",
        "native_gemini_1": "Gemini 1 eligible", "native_gemini_2": "Gemini 2 eligible",
        "native_gemini_3": "Gemini 3 eligible", "native_gpt_1": "GPT 1 eligible",
        "matched_single_run": "Matched single-run", "full_with_p6_fallback": "Full with P6 fallback",
    }
    table = metrics.pivot(index=["cohort", "pairs", "model"], columns="metric", values="estimate")
    for (cohort, pairs, model), row in table.iterrows():
        lines.append(f"| {labels[cohort]} | {pairs:,} | {LABELS[model]} | {row.roc_auc:.4f} | "
                     f"{row.pair_accuracy:.2%} | {row.log_loss:.4f} | {row.brier:.4f} |")
    lines.extend([
        "", "## Paired changes and 95% intervals", "",
        "Each difference is the first model minus the reference. Lower log loss and Brier are better. "
        "Intervals use 1,000 paired discussion resamples of fixed out-of-fold predictions.", "",
        "| Cohort | Comparison | Δ ROC-AUC | Δ accuracy | Δ log loss | Δ Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for (cohort, comparison), group in contrasts.groupby(["cohort", "comparison"], sort=False):
        ordered = group.set_index("metric").loc[["roc_auc", "pair_accuracy", "log_loss", "brier"]]
        numbers = [
            f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]" for row in ordered.itertuples()
        ]
        lines.append(f"| {labels[cohort]} | {comparison} | " + " | ".join(numbers) + " |")
    lines.extend([
        "", "On each representation-specific cohort the comparison uses its own tuned P6 reference. "
        "The full-cohort policy uses the augmented model from that representation's eligible fit "
        "and the full-cohort P6 prediction for pairs with incomplete features. Full-cohort differences "
        "therefore reflect both annotation availability and the fitted prediction policy.", "",
        "These are training-set cross-validation estimates conditional on the archived design and fits.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, baseline, config_path, output):
    recipe = load_yaml(config_path)
    if recipe["dataset_split"] != "train" or recipe["baseline"] != "p6":
        raise ValueError("This evaluation requires the training P6 baseline.")
    model_path = config_path.parent / recipe["model_selection_config"]
    model_config = load_yaml(model_path)
    assignments, _, original, _ = load_training(run, baseline, model_config)
    designs, eligible = load_representations(run, assignments, original["p6"], recipe)
    coverage, fold_coverage = coverage_counts(assignments, eligible)
    with threadpool_limits(limits=1):
        fits, inner_scores, tuning, splits = obtain_fits(assignments, designs, eligible, model_config)
        metrics, contrasts, oof = evaluate_cohorts(assignments, eligible, fits)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        for name, table in {
            "performance": metrics, "paired_intervals": contrasts, "oof_predictions": oof,
            "selected_hyperparameters": tuning, "inner_validation_scores": inner_scores,
            "inner_split_assignments": splits, "coverage": coverage, "coverage_by_fold": fold_coverage,
            "pair_eligibility": assignments[IDENTIFIERS].join(eligible),
        }.items():
            table.to_parquet(stage / f"{name}.parquet", index=False)
        sources = [run / "analysis/run_features.parquet", baseline / "oof_predictions.parquet"]
        sources.extend(run / "analysis" / f"features_{name}.parquet" for name in REPRESENTATIONS)
        metadata = {
            "comparison_config": recipe, "model_selection": model_config,
            "scikit_learn_version": sklearn_version,
            "training_pairs": len(assignments),
            "outer_folds": assignments["fold"].value_counts().sort_index().to_dict(),
            "input_hashes": {str(path): input_fingerprint(path) for path in sources},
        }
        (stage / "predictive_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        report(stage / "repetition_annotator_report.md", coverage, metrics, contrasts)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(f"Saved prefix and single-run comparisons to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.config, args.output or args.run / "predictive/repetition_annotators")
