"""Compare training and outer-validation accuracy for the five frozen classifiers."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bootstrap_classifier_comparison import MODELS
from setup_classifier_comparison import RESULTS, input_fingerprint


TITLES = ("Linear LR", "Signed interactions", "GAM", "Random forest", "XGBoost")
COLORS = ("#19727a", "#89538b", "#b45932")


def fold_gaps(run):
    manifest = json.loads((run / "comparison_metadata.json").read_text())
    if (manifest["phase"], manifest["split"]) != (3, "train"):
        raise ValueError("Expected the training-only five-model comparison.")
    predictions = pd.read_parquet(run / "oof_predictions.parquet")
    counts = predictions["fold"].value_counts().sort_index()
    if not predictions["pair_id"].is_unique or len(predictions) != manifest["pairs"] or counts.index.tolist() != [1, 2, 3]:
        raise ValueError("Expected one original-pair prediction on each saved training fold.")
    reports = []
    for name, run_id in manifest["runs"].items():
        source = RESULTS / run_id
        if input_fingerprint(source / "oof_predictions.parquet") != manifest["prediction_hashes"][name]:
            raise ValueError(f"The archived {name} predictions changed since the comparison.")
        fields = ["model", "outer_fold", "training_accuracy", "pairwise_accuracy"]
        reports.append(pd.read_csv(source / "outer_folds.csv", usecols=fields))
    folds = pd.concat(reports, ignore_index=True).rename(columns={"pairwise_accuracy": "validation_accuracy"})
    if set(folds["model"]) != set(MODELS) or len(folds) != len(MODELS) * len(counts):
        raise ValueError("Expected one accuracy report per model and outer fold.")
    if folds.duplicated(["model", "outer_fold"]).any():
        raise ValueError("Duplicate model and fold report.")
    if not folds[["training_accuracy", "validation_accuracy"]].apply(lambda values: values.between(0, 1).all()).all():
        raise ValueError("Expected valid training and validation accuracies.")
    folds["validation_pairs"] = folds["outer_fold"].map(counts)
    folds["training_pairs"] = len(predictions) - folds["validation_pairs"]
    for record in folds.itertuples():
        check = predictions["fold"].eq(record.outer_fold)
        actual = predictions.loc[check, record.model].ge(.5).eq(predictions.loc[check, "a_wins"]).mean()
        np.testing.assert_allclose(record.validation_accuracy, actual, atol=1e-12)
    folds["gap"] = folds["training_accuracy"] - folds["validation_accuracy"]
    summary = folds.groupby("model", sort=True).agg(
        mean_training_accuracy=("training_accuracy", "mean"),
        mean_validation_accuracy=("validation_accuracy", "mean"),
        mean_gap=("gap", "mean"), smallest_gap=("gap", "min"), largest_gap=("gap", "max"),
    ).reset_index()
    return folds.sort_values(["model", "outer_fold"]), summary


def plot_fit_gaps(folds, path):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12.3, 4.5), sharey=True, layout="constrained")
    for ax, model, title in zip(axes, MODELS, TITLES, strict=True):
        for record, color in zip(folds.loc[folds["model"].eq(model)].itertuples(), COLORS, strict=True):
            ax.plot([0, 1], [100 * record.training_accuracy, 100 * record.validation_accuracy],
                    marker="o", markersize=4, linewidth=1.6, color=color, label=f"Fold {record.outer_fold}")
        ax.set(xticks=[0, 1], xticklabels=["Training", "Validation"], xlim=(-.14, 1.14), title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Pairwise accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Training and validation accuracy by outer fold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-run", type=Path)
    args = parser.parse_args()
    run = args.comparison_run or sorted(RESULTS.glob("*/comparison_metadata.json"))[-1].parent
    folds, summary = fold_gaps(run)
    output = run / "fit_diagnostics"
    output.mkdir(exist_ok=True)
    folds.to_csv(output / "fit_gap_by_fold.csv", index=False)
    summary.to_csv(output / "fit_gap_summary.csv", index=False)
    plot_fit_gaps(folds, output / "training_validation_accuracy.png")
    print(summary.round(5).to_string(index=False))
    print(f"Saved fit diagnostics to {output}")


if __name__ == "__main__":
    main()
