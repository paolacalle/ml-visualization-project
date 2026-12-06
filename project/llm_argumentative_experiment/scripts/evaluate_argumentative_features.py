"""Evaluate single-feature additions and matched annotator contrasts offline."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from evaluate_full_gemini import BASELINES, P6, load_training, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, METRICS, REPLY_KEY, input_fingerprint, pair_differences, statistics
from prepare_full_training import EXPERIMENT, FULL, load_protocol
from config_loader import load_yaml

CONFIG = EXPERIMENT / "config/predictive_argumentative_discovery.yaml"


def load_discovery_inputs(run, baseline, model_config):
    assignments, archive, baseline_designs, _ = load_training(run, baseline, model_config)
    frozen, _ = load_protocol(run / "protocol")
    definitions = frozen["features"]["features"]
    matrices = {
        model: pd.read_parquet(run / "analysis" / f"features_{name}.parquet").set_index(REPLY_KEY)[list(definitions)]
        for model, name in (("gemini", "gemini_3"), ("gpt", "gpt_1"))
    }
    if len(definitions) != 25:
        raise ValueError("The discovery experiment expects all 25 argumentative features.")
    pd.testing.assert_index_equal(matrices["gemini"].index, matrices["gpt"].index)
    differences = {
        model: pair_differences(assignments, frame).rename(columns=lambda col: col.removeprefix("a_minus_b_"))
        for model, frame in matrices.items()
    }
    return assignments, archive, baseline_designs, definitions, matrices, differences


def plan_cohorts(assignments, base, differences, features):
    """Share tuning and paired resamples only when pair membership is exactly equal."""
    cohorts = {}
    view_rows = []

    def add_cohort(eligible):
        key = eligible.to_numpy(dtype=bool).tobytes()
        if key not in cohorts:
            name = f"eligible_{len(cohorts) + 1:02d}"
            frame = assignments.loc[eligible]
            if set(frame["fold"]) != set(assignments["fold"]) or not frame.groupby("fold")["a_wins"].nunique().eq(2).all():
                raise ValueError(f"Feature cohort {name} lacks both outcomes in every outer fold.")
            cohorts[key] = {
                "name": name, "assignments": frame, "designs": {family: base[family] for family in BASELINES},
                "contrasts": [],
            }
        return cohorts[key]

    for feature in features:
        gemini, gpt = (differences[name][feature].notna() for name in ("gemini", "gpt"))
        for scope, eligible, models in (
            ("native", gemini, ("gemini",)),
            ("native", gpt, ("gpt",)),
            ("matched", gemini & gpt, ("gemini", "gpt")),
        ):
            plan = add_cohort(eligible)
            for family in BASELINES:
                keys = {}
                for model in models:
                    key = f"{family}__{model}__{feature}"
                    keys[model] = key
                    if key not in plan["designs"]:
                        plan["designs"][key] = base[family].join(differences[model][feature].rename("argumentative"))
                    plan["contrasts"].append({
                        "scope": scope, "feature": feature, "baseline": family, "comparison": "incremental",
                        "annotator": model, "candidate": key, "reference": family,
                    })
                    view_rows.append({
                        "scope": scope, "feature": feature, "baseline": family,
                        "annotator": model, "cohort": plan["name"], "candidate": key, "reference": family,
                    })
                if scope == "matched":
                    plan["contrasts"].append({
                        "scope": scope, "feature": feature, "baseline": family, "comparison": "annotator",
                        "annotator": "gemini_vs_gpt", "candidate": keys["gemini"], "reference": keys["gpt"],
                    })
    return list(cohorts.values()), pd.DataFrame(view_rows)


def performance(frame, scores, contrasts, cohort):
    point, draws = statistics(frame, scores.to_numpy().T)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    positions = {name: index for index, name in enumerate(scores.columns)}
    pairs, discussions = len(frame), frame["post_id"].nunique()
    models = [{
        "cohort": cohort, "model": model, "metric": metric,
        "estimate": point[i, j], "ci_low": low[i, j], "ci_high": high[i, j],
        "pairs": pairs, "discussions": discussions, "bootstrap_draws": len(draws),
    } for model, i in positions.items() for j, metric in enumerate(METRICS)]
    changes = []
    for contrast in contrasts:
        i, j = positions[contrast["candidate"]], positions[contrast["reference"]]
        delta = point[i] - point[j]
        sampled = draws[:, i] - draws[:, j]
        dlow, dhigh = np.quantile(sampled, [0.025, 0.975], axis=0)
        # Center bootstrap differences on the fitted estimate for a two-sided null comparison.
        pvalues = (1 + (np.abs(sampled - delta) >= np.abs(delta)).sum(axis=0)) / (len(draws) + 1)
        changes.extend({
            **contrast, "cohort": cohort, "metric": metric,
            "candidate_estimate": point[i, k], "reference_estimate": point[j, k],
            "difference": delta[k], "ci_low": dlow[k], "ci_high": dhigh[k],
            "bootstrap_p": pvalues[k], "pairs": pairs, "discussions": discussions,
        } for k, metric in enumerate(METRICS))
    return pd.DataFrame(models), pd.DataFrame(changes)


def holm_adjust(changes, metrics):
    result = changes.copy()
    result["holm_p"] = np.nan
    confirm = result.loc[result["metric"].isin(metrics)]
    family = ["scope", "baseline", "comparison", "annotator"]
    for _, group in confirm.groupby(family):
        ordered = group.sort_values("bootstrap_p", kind="stable")
        values = ordered["bootstrap_p"].to_numpy()
        adjusted = np.minimum(1, np.maximum.accumulate(values * np.arange(len(values), 0, -1)))
        result.loc[ordered.index, "holm_p"] = adjusted
    return result


def write_report(path, results, coefficients, coverage):
    lines = [
        "# Individual argumentative feature discovery", "",
        "Each augmentation adds one argumentative feature to controls or P6. Gemini uses its "
        "three scheduled runs. GPT uses one. Each native comparison tunes its baseline on the "
        "same eligible observations as its augmentation. Matched comparisons use the intersection "
        "of valid Gemini and GPT pair differences for the feature.", "",
        f"The analysis used {len(coverage)} distinct pair cohorts across the 25 features and all comparisons. "
        "The three archived discussion folds served as outer folds. Training-only scaling and "
        "grouped inner tuning selected L1/L2 regularization by mean validation log loss.", "",
        "Paired 95% intervals are pointwise and conditional on fixed out-of-fold predictions. "
        "Holm adjustments cover the 25 features and both primary metrics (ROC-AUC and log loss) "
        "within each cohort type, baseline, and contrast family, separated by annotator for augmentation tests. "
        "Bootstrap tests are exploratory.", "",
        "## Largest native log-loss improvements", "",
        "Rows show the three lowest loss differences for each baseline and annotator. Negative differences "
        "favor adding the feature. Other results, including matched comparisons, are retained in the tables.", "",
        "| Baseline | Annotator | Feature | Pairs | Δ log loss [95% CI] | Holm p | Mean standardized coefficient |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    native = results.query("scope=='native' and metric=='log_loss'")
    coefficient_map = coefficients.set_index(["cohort", "model"])["mean_coefficient"]
    for _, group in native.groupby(["baseline", "annotator"]):
        for row in group.nsmallest(3, "difference").itertuples():
            coef = coefficient_map.loc[(row.cohort, row.candidate)]
            lines.append(
                f"| {row.baseline} | {row.annotator} | {row.feature} | {row.pairs:,} | "
                f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}] | "
                f"{row.holm_p:.5f} | {coef:+.3f} |"
            )
    significant = results.loc[results["holm_p"].lt(.05)]
    lines.extend([
        "", f"{len(significant)} primary-metric contrasts had Holm-adjusted p below 0.05. "
        "Coefficient signs describe the association of a larger A-minus-B feature with the probability "
        "that A wins after adjustment for the specified baseline. Feature effects and their selection "
        "stability are exploratory.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, baseline, config_path, output):
    recipe = load_yaml(config_path)
    if (recipe["dataset_split"] != "train" or recipe["representations"] != {"gemini": "gemini_3", "gpt": "gpt_1"}
            or recipe["baseline_families"] != list(BASELINES) or recipe["multiplicity"] != "holm"):
        raise ValueError("Expected the training-only Gemini 3 and GPT 1 discovery configuration.")
    model_config = load_yaml(config_path.parent / recipe["model_selection_config"])
    assignments, _, base, features, _, differences = load_discovery_inputs(run, baseline, model_config)
    plans, mapping = plan_cohorts(assignments, base, differences, features)
    performance_rows, contrast_rows, predictions, tuning, inner, splits, sizes, coefficients = (
        [], [], [], [], [], [], [], [],
    )
    with threadpool_limits(limits=1):
        for plan in plans:
            frame, cohort = plan["assignments"], plan["name"]
            scores, losses, chosen, inner_folds = nested_oof(
                frame, plan["designs"], model_config, cohort, coefficients=coefficients,
            )
            metrics, contrasts = performance(frame, scores, plan["contrasts"], cohort)
            performance_rows.append(metrics)
            contrast_rows.append(contrasts)
            predictions.append(frame[IDENTIFIERS].join(scores).melt(
                id_vars=IDENTIFIERS, var_name="model", value_name="oof_probability_a_wins",
            ).assign(cohort=cohort))
            tuning.append(chosen)
            inner.append(losses)
            splits.append(inner_folds)
            sizes.append({
                "cohort": cohort, "pairs": len(frame), "discussions": frame["post_id"].nunique(),
                "fold_1": int(frame["fold"].eq(1).sum()), "fold_2": int(frame["fold"].eq(2).sum()),
                "fold_3": int(frame["fold"].eq(3).sum()), "fitted_designs": len(scores.columns),
            })
            print(f"Completed {cohort} with {len(frame):,} pairs and {len(scores.columns)} nested model designs.", flush=True)
    contrasts = holm_adjust(pd.concat(contrast_rows, ignore_index=True), recipe["primary_incremental_metrics"])
    coeff = pd.DataFrame(coefficients)
    coeff_summary = coeff.assign(
        positive=coeff["standardized_coefficient"].gt(0), negative=coeff["standardized_coefficient"].lt(0),
        zero=coeff["standardized_coefficient"].eq(0),
    ).groupby(["cohort", "model"], as_index=False).agg(
        mean_coefficient=("standardized_coefficient", "mean"), minimum=("standardized_coefficient", "min"),
        maximum=("standardized_coefficient", "max"), positive_folds=("positive", "sum"),
        negative_folds=("negative", "sum"), zero_folds=("zero", "sum"),
    )
    coverage = pd.DataFrame(sizes)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        tables = {
            "performance": pd.concat(performance_rows, ignore_index=True), "paired_intervals": contrasts,
            "oof_predictions": pd.concat(predictions, ignore_index=True), "comparison_mapping": mapping,
            "cohort_coverage": coverage, "selected_hyperparameters": pd.concat(tuning, ignore_index=True),
            "inner_validation_scores": pd.concat(inner, ignore_index=True),
            "inner_split_assignments": pd.concat(splits, ignore_index=True),
            "fold_coefficients": coeff, "coefficient_summary": coeff_summary,
        }
        for name, table in tables.items():
            table.to_parquet(stage / f"{name}.parquet", index=False)
        sources = [baseline / "oof_predictions.parquet", run / "prepared/pair_manifest.parquet"]
        sources.extend(run / "analysis" / f"features_{name}.parquet" for name in recipe["representations"].values())
        metadata = {
            "discovery_config": recipe, "model_selection": model_config, "scikit_learn_version": sklearn_version,
            "training_pairs": len(assignments), "outer_folds": assignments["fold"].value_counts().sort_index().to_dict(),
            "input_hashes": {str(source): input_fingerprint(source) for source in sources},
        }
        (stage / "predictive_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        write_report(stage / "individual_feature_report.md", contrasts, coeff_summary, coverage)
        for file in stage.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.config, args.output or args.run / "predictive/feature_discovery")
