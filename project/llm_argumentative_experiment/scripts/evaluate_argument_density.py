"""Test claims and premises per 100 words on the archived Gemini training cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_argument_length_regimes import CONFIG, LABELS, MODELS, WORD, design_builder, inputs
from config_loader import load_yaml
from evaluate_argument_length_sensitivity import pair_keys
from evaluate_full_gemini import compare, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, input_fingerprint
from prepare_full_training import FULL

DENSITY = "density"
VARIANTS = {
    "M1": MODELS["M1"],
    "M5": MODELS["M5"],
    DENSITY: ("Controls + count densities", ("length", "timing", "density")),
}
CONTRASTS = [
    (DENSITY, "M5", "density_vs_raw_counts"),
    (DENSITY, "M1", "density_vs_controls"),
    ("M5", "M1", "raw_counts_vs_controls"),
]


def reproduce_references(scores, assignments, path):
    archive = pd.read_parquet(path).query("cohort == 'unrestricted' and training_regime == 'unrestricted'")
    columns = [*IDENTIFIERS, "oof_probability_a_wins"]
    errors = {}
    for name in ("M1", "M5"):
        old = archive.loc[archive["model"].eq(name), columns].set_index("pair_id", drop=False)
        if not old.index.is_unique or set(old.index) != set(assignments.index):
            raise ValueError(f"The archived {name} model used different training pairs.")
        old = old.loc[assignments.index]
        pd.testing.assert_frame_equal(old[IDENTIFIERS], assignments[IDENTIFIERS])
        expected = old["oof_probability_a_wins"]
        np.testing.assert_allclose(scores[name], expected, rtol=0, atol=1e-12)
        errors[name] = float(np.abs(scores[name] - expected).max())
    return errors


def write_report(output, metrics, changes, errors):
    lines = [
        "# Raw argumentative counts versus count density", "",
        "The models use the same 3,053 Gemini-complete training pairs as the length-regime experiment. "
        "Claim and premise density are the corresponding three-run aggregate counts multiplied by 100 "
        "and divided by the reply's word count. Valid zeros remain zero. Features enter the model as "
        "signed A-minus-B differences with fold-local standard deviation scaling and no intercept.", "",
        "M1 and M5 reproduce their archived unrestricted predictions within 1e-12. Each model was trained "
        "on the unrestricted portion of each outer training fold. The subgroup tables slice those same "
        "out-of-fold predictions. L1 or L2 and C were selected by mean grouped inner-validation log loss. "
        "A prediction of exactly 0.5 earns half credit for pair accuracy.", "",
        "## Unrestricted and subgroup performance", "",
        "| Cohort | Pairs | Discussions | Model | ROC-AUC | Accuracy | Log loss | Brier |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for cohort, label in LABELS.items():
        values = metrics.loc[metrics["cohort"].eq(cohort)].pivot(
            index=["model", "pairs", "discussions"], columns="metric", values="estimate",
        ).reindex(list(VARIANTS), level="model")
        for (name, pairs, discussions), row in values.iterrows():
            lines.append(f"| {label} | {pairs:,} | {discussions:,} | {VARIANTS[name][0]} | "
                         f"{row.roc_auc:.4f} | {row.pair_accuracy:.2%} | {row.log_loss:.4f} | {row.brier:.4f} |")
    lines.extend([
        "", "## Paired log-loss comparisons", "",
        "Differences are candidate minus reference. Negative values favor the candidate. "
        "Intervals use 1,000 paired discussion-bootstrap draws. The unrestricted density versus raw-count "
        "contrast is primary. Subgroup contrasts are exploratory.", "",
        "| Cohort | Candidate | Reference | Difference [95% CI] |",
        "| --- | --- | --- | ---: |",
    ])
    for row in changes.loc[changes["metric"].eq("log_loss")].itertuples():
        lines.append(f"| {LABELS[row.cohort]} | {VARIANTS[row.model][0]} | {VARIANTS[row.reference][0]} | "
                     f"{row.difference:+.5f} [{row.ci_low:+.5f}, {row.ci_high:+.5f}] |")
    lines.extend([
        "", f"Maximum absolute prediction differences from the archive were {errors['M1']:.3g} for M1 "
        f"and {errors['M5']:.3g} for M5.", "",
        "- [All metrics](performance.parquet) and [paired intervals for all four metrics](paired_intervals.parquet)",
        "- [Out-of-fold predictions](oof_predictions.parquet) and [reply density distributions](density_distributions.parquet)",
        "- [Selected hyperparameters](selected_hyperparameters.parquet), [inner scores](inner_validation.parquet), "
        "[grouped inner assignments](inner_split_assignments.parquet), and [protocol](protocol.json)", "",
    ])
    (output / "argument_density_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, config, output):
    plan = load_yaml(config)
    model = load_yaml(config.parent / plan["model_selection_config"])
    controls = load_yaml(config.parent / plan["flexible_controls_config"])
    model = {**model, "solver": controls["solver"], "symmetric_pairs": True}
    cohorts, replies, groups, sources = inputs(run, plan, model)
    counts = groups["counts"]
    values = replies[counts].div(replies[WORD], axis=0).mul(100).add_suffix("_per_100_words")
    features = replies.join(values, validate="one_to_one")
    groups = {**groups, "density": values.columns.to_list()}
    unrestricted = cohorts["unrestricted"]
    fit_audit = []
    with threadpool_limits(limits=1):
        scores, inner, tuning, splits = nested_oof(
            unrestricted, dict.fromkeys(VARIANTS), model, "unrestricted",
            partition_designs=design_builder(features, groups, controls, "unrestricted", fit_audit, models=VARIANTS),
        )
        old_path = run / "predictive/argument_length_regimes/oof_predictions.parquet"
        errors = reproduce_references(scores, unrestricted, old_path)

        performance, changes, predictions, distributions = [], [], [], []
        for cohort, pairs in cohorts.items():
            metrics, intervals, oof = compare(
                pairs, scores.loc[pairs.index], CONTRASTS, cohort=cohort,
                method="unrestricted_nested_tuned", half_credit_ties=True,
            )
            performance.extend(metrics)
            changes.extend(intervals)
            predictions.append(oof)
            summary = values.loc[pair_keys(pairs)].describe(percentiles=[.05, .25, .5, .75, .95]).T
            distributions.append(summary.rename_axis("feature").reset_index().assign(cohort=cohort))

    output.mkdir(parents=True, exist_ok=True)
    metrics, intervals = pd.DataFrame(performance), pd.DataFrame(changes)
    tables = {
        "performance": metrics, "paired_intervals": intervals, "oof_predictions": pd.concat(predictions, ignore_index=True),
        "inner_validation": inner, "selected_hyperparameters": tuning, "inner_split_assignments": splits,
        "fit_partitions": pd.DataFrame(fit_audit), "density_distributions": pd.concat(distributions, ignore_index=True),
    }
    for name, table in tables.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    protocol = {
        "plan": plan, "model_selection": model, "models": VARIANTS, "contrasts": CONTRASTS,
        "density_count_multiplier": 100, "primary_metric": "log_loss", "primary_contrast": "density_vs_raw_counts",
        "reference_max_absolute_probability_error": errors,
        "input_sha256": {str(path): input_fingerprint(path) for path in [*sources.values(), old_path, config]},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    write_report(output, metrics, intervals, errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.config, args.output or args.run / "predictive/argument_density")
