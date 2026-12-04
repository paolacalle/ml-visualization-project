"""Compare out-of-fold permutation importance for the five P6 classifiers."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import xgboost

from bootstrap_classifier_comparison import MODELS
from setup_classifier_comparison import IDENTIFIERS, RESULTS, input_fingerprint, metrics, paired, paired_probabilities
from train_additive_splines import fit_model as fit_gam
from train_logistic_variants import fit_logistic, signed_interactions
from train_random_forest import fit_forest
from train_xgboost import fit_xgboost


REPEATS = 30
METRICS = ("pairwise_accuracy", "roc_auc", "log_loss")


def selected_settings(manifest):
    reports, saved_metadata = [], {}
    for name, run_id in manifest["runs"].items():
        source = RESULTS / run_id
        if input_fingerprint(source / "oof_predictions.parquet") != manifest["prediction_hashes"][name]:
            raise ValueError(f"The {name} archive differs from the paired comparison.")
        reports.append(pd.read_csv(source / "outer_folds.csv"))
        saved_metadata[name] = json.loads((source / f"{name}_metadata.json").read_text())
    if saved_metadata["xgboost"]["xgboost_version"] != xgboost.__version__:
        raise ValueError("Use the XGBoost version recorded in the archived run.")
    settings = pd.concat(reports).set_index(["model", "outer_fold"])
    if not settings.index.is_unique:
        raise ValueError("Expected one saved setting per model and fold.")
    return settings, saved_metadata


def fit_selected(x, y, settings, metadata, fold):
    forest = settings.loc[("M4", fold)]
    boosted = settings.loc[("M5", fold)]
    gam = settings.loc[("M3", fold)]
    return {
        "M1": fit_logistic(x, y, settings.loc[("M1", fold), "selected_C"]),
        "M2": fit_logistic(signed_interactions(x), y, settings.loc[("M2", fold), "selected_C"]),
        "M3": fit_gam(x, y, int(gam["selected_splines"]), gam["selected_roughness"]),
        "M4": fit_forest(x, y, {
            "n_estimators": int(forest["n_estimators"]),
            "min_samples_leaf": int(forest["min_samples_leaf"]),
            "max_depth": None if pd.isna(forest["max_depth"]) else int(forest["max_depth"]),
        }, jobs=metadata["forest"]["jobs"]),
        "M5": fit_xgboost(x, y, {
            "n_estimators": int(boosted["n_estimators"]), "max_depth": int(boosted["max_depth"]),
            "learning_rate": boosted["learning_rate"], "subsample": boosted["subsample"],
        }, jobs=metadata["xgboost"]["jobs"]),
    }


def score_models(models, x):
    interaction = signed_interactions(x)
    return {
        name: paired_probabilities(model, interaction if name == "M2" else x)[0]
        for name, model in models.items()
    }


def permutation_importance(pairs, features, saved, settings, metadata):
    x = pairs[features]
    y = pairs["a_wins"].to_numpy()
    perturbed = np.full((len(MODELS), len(features), REPEATS, len(y)), np.nan)
    rng = np.random.default_rng(paired.SEED)
    for fold in sorted(pairs["fold"].unique()):
        check = pairs["fold"].eq(fold).to_numpy()
        validation = x.loc[check]
        fitted = fit_selected(x.loc[~check], y[~check], settings, metadata, fold)
        original = score_models(fitted, validation)
        for name, scores in original.items():
            np.testing.assert_allclose(scores, saved.loc[check, name], atol=1e-12, rtol=1e-10)
        values = validation.to_numpy()
        for position in range(len(features)):
            batch = np.tile(values, (REPEATS, 1))
            batch[:, position] = np.concatenate([rng.permutation(values[:, position]) for _ in range(REPEATS)])
            shuffled = pd.DataFrame(batch, columns=features)
            for index, (name, scores) in enumerate(score_models(fitted, shuffled).items()):
                assert name == MODELS[index]
                perturbed[index, position][:, check] = scores.reshape(REPEATS, len(validation))
        print(f"Finished permuting all features on outer fold {fold}", flush=True)
    if not np.isfinite(perturbed).all():
        raise ValueError("Missing validation predictions after permutation.")

    rows = []
    for model_index, name in enumerate(MODELS):
        baseline = metrics(y, saved[name])
        for feature_index, feature in enumerate(features):
            for repeat, probability in enumerate(perturbed[model_index, feature_index], 1):
                shuffled = metrics(y, probability)
                rows.extend({
                    "model": name, "feature": feature, "repeat": repeat, "metric": metric,
                    "importance": (shuffled[metric] - baseline[metric]) if metric == "log_loss"
                    else (baseline[metric] - shuffled[metric]),
                } for metric in METRICS)
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby(["model", "feature", "metric"], sort=False)["importance"].agg(
        mean="mean", shuffle_sd="std",
    ).reset_index()
    return repeats, summary


def plot_importance(summary, path):
    order = summary.loc[summary["model"].eq("M3") & summary["metric"].eq("pairwise_accuracy")]
    order = order.sort_values("mean", ascending=False)["feature"]
    feature_labels = {
        "word_count": "Word count", "mean_content_word_zipf": "Content-word frequency",
        "log1p_reply_delay_minutes": "Reply delay", "has_external_link": "External link",
        "net_sentiment": "Net sentiment", "op_cosine": "OP–reply similarity", "1st person pl.": "First-person plural",
    }
    features = [value.removeprefix("a_minus_b_").removeprefix("strategy::") for value in order]
    labels = [feature_labels.get(value, value) for value in features]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.1), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, METRICS[:2], ["Accuracy loss (pp)", "ROC-AUC loss (×100)"], strict=True):
        matrix = summary.loc[summary["metric"].eq(metric)].pivot(index="feature", columns="model", values="mean")
        values = 100 * matrix.loc[order, list(MODELS)].to_numpy()
        limit = max(float(np.abs(values).max()), .01)
        norm = TwoSlopeNorm(0, -limit, limit)
        chart = ax.imshow(values, cmap="RdBu", norm=norm, aspect="auto")
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            color = "white" if norm(value) < .19 or norm(value) > .8 else "#18252b"
            label = "0.00" if abs(value) < .005 else f"{value:.2f}"
            ax.text(column, row, label, ha="center", va="center", fontsize=9, color=color)
        ax.set(xticks=range(len(MODELS)), xticklabels=MODELS, yticks=range(len(order)), yticklabels=labels, title=title)
        fig.colorbar(chart, ax=ax, shrink=.80)
        ax.tick_params(length=0)
    fig.suptitle("Out-of-fold permutation importance on the same P6 features")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-run", type=Path)
    args = parser.parse_args()
    run = args.comparison_run or sorted(RESULTS.glob("*/comparison_metadata.json"))[-1].parent
    manifest = json.loads((run / "comparison_metadata.json").read_text())
    source = RESULTS / manifest["setup_run"] / "frozen_p6_training_pairs.parquet"
    if manifest["split"] != "train" or input_fingerprint(source) != manifest["frozen_pairs_sha256"]:
        raise ValueError("Expected the frozen training-only comparison.")
    features = json.loads((source.parent / "setup_metadata.json").read_text())["features"]
    pairs = pd.read_parquet(source)
    saved = pd.read_parquet(run / "oof_predictions.parquet")
    pd.testing.assert_frame_equal(pairs[IDENTIFIERS], saved[IDENTIFIERS])
    settings, metadata = selected_settings(manifest)
    with threadpool_limits(limits=1):
        repeats, summary = permutation_importance(pairs, features, saved, settings, metadata)
    output = run / "feature_importance"
    output.mkdir(exist_ok=True)
    repeats.to_csv(output / "permutation_repeats.csv", index=False)
    summary.to_csv(output / "permutation_importance.csv", index=False)
    (output / "importance_metadata.json").write_text(json.dumps({
        "phase": "4C", "split": "train", "seed": paired.SEED, "repeats": REPEATS,
        "features": features, "models": MODELS, "retuned": False,
        "permutation": "original rows within each outer validation fold, shared across models",
        "predictions_sha256": input_fingerprint(run / "oof_predictions.parquet"),
    }, indent=2) + "\n")
    plot_importance(summary, output / "permutation_importance.png")
    accuracy = summary.loc[summary["metric"].eq("pairwise_accuracy")]
    print((100 * accuracy.pivot(index="feature", columns="model", values="mean")).round(3).to_string())
    print(f"Saved permutation importance to {output}")


if __name__ == "__main__":
    main()
