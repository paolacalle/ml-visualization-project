"""Compare the frozen classifier predictions with a paired discussion bootstrap."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import IDENTIFIERS, RESULTS, input_fingerprint, metrics, paired
from train_p5_topic_interactions import discussion_weights

MODELS = ("M1", "M2", "M3", "M4", "M5")
METRICS = ("pairwise_accuracy", "roc_auc", "log_loss", "brier_score")


def load_comparison(logistic, gam, forest, boosted):
    logistic_metadata = json.loads((logistic / "logistic_metadata.json").read_text())
    if logistic_metadata["split"] != "train":
        raise ValueError("Expected the training-only M1 and M2 run.")
    setup = RESULTS / logistic_metadata["setup_run"]
    source = setup / "frozen_p6_training_pairs.parquet"
    digest = input_fingerprint(source)
    inner_digest = input_fingerprint(logistic / "inner_fold_assignments.parquet")
    if logistic_metadata["frozen_pairs_sha256"] != digest:
        raise ValueError("The frozen training data differ from the logistic inputs.")
    assignments = pd.read_parquet(source, columns=IDENTIFIERS)
    predictions = pd.read_parquet(logistic / "oof_predictions.parquet", columns=[*IDENTIFIERS, "M1", "M2"])
    pd.testing.assert_frame_equal(predictions[IDENTIFIERS], assignments)
    paths = {"logistic": logistic, "gam": gam, "forest": forest, "xgboost": boosted}
    for key, name in zip(("gam", "forest", "xgboost"), MODELS[2:], strict=True):
        run = paths[key]
        metadata = json.loads((run / f"{key}_metadata.json").read_text())
        if (metadata["split"], metadata["logistic_run"], metadata["frozen_pairs_sha256"], metadata["inner_folds_sha256"]) != (
            "train", logistic.name, digest, inner_digest,
        ):
            raise ValueError(f"{name} has different training data or nested folds.")
        saved = pd.read_parquet(run / "oof_predictions.parquet", columns=[*IDENTIFIERS, name])
        pd.testing.assert_frame_equal(saved[IDENTIFIERS], assignments)
        predictions[name] = saved[name]
    if (not predictions["pair_id"].is_unique
            or not predictions.groupby("post_id")["fold"].nunique().eq(1).all()
            or not predictions[list(MODELS)].apply(lambda column: column.between(0, 1).all()).all()):
        raise ValueError("Expected one valid prediction per original pair for all five models.")
    return predictions, {
        "setup_run": setup.name, "frozen_pairs_sha256": digest, "inner_folds_sha256": inner_digest,
        "runs": {key: path.name for key, path in paths.items()},
        "prediction_hashes": {key: input_fingerprint(path / "oof_predictions.parquet") for key, path in paths.items()},
    }


def paired_bootstrap(predictions):
    y = predictions["a_wins"].to_numpy()
    probability = predictions[list(MODELS)].to_numpy()
    correct = (probability >= .5) == y[:, None]
    safe = np.clip(probability, np.finfo(float).eps, 1 - np.finfo(float).eps)
    loss = -np.where(y[:, None] == 1, np.log(safe), np.log1p(-safe))
    brier = (probability - y[:, None]) ** 2
    point = pd.DataFrame([{"model": name, **metrics(y, predictions[name])} for name in MODELS]).set_index("model")
    point["correct_pairs"] = correct.sum(axis=0)

    draws = np.stack([
        np.column_stack([
            np.average(correct, weights=weights, axis=0),
            [roc_auc_score(y, p, sample_weight=weights) for p in probability.T],
            np.average(loss, weights=weights, axis=0),
            np.average(brier, weights=weights, axis=0),
        ])
        for weights in discussion_weights(predictions["post_id"])
        if weights[y == 0].any() and weights[y == 1].any()
    ])
    difference = draws[:, 1:] - draws[:, :1]
    low, high = np.quantile(difference, [.025, .975], axis=0)
    result = []
    for index, name in enumerate(MODELS[1:]):
        result.extend({
            "model": name, "reference": "M1", "metric": metric,
            "change": point.loc[name, metric] - point.loc["M1", metric],
            "ci_low": low[index, column], "ci_high": high[index, column],
        } for column, metric in enumerate(METRICS))
    return point.reset_index(), pd.DataFrame(result), len(draws)


def plot_changes(intervals, path):
    names = ["Signed interactions", "GAM", "Random forest", "XGBoost"]
    labels = ["Accuracy change (pp)", "ROC-AUC change", "Log loss change", "Brier score change"]
    positions = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, metric, label in zip(axes.flat, METRICS, labels, strict=True):
        rows = intervals.loc[intervals["metric"].eq(metric)].set_index("model").loc[list(MODELS[1:])]
        factor = 100 if metric == "pairwise_accuracy" else 1
        ax.axvline(0, color="#68747a", linestyle="--", linewidth=1)
        ax.hlines(positions, factor * rows["ci_low"], factor * rows["ci_high"], color="#19727a", linewidth=1.7)
        ax.scatter(factor * rows["change"], positions, color="#125158", s=27, zorder=3)
        ax.set(yticks=positions, yticklabels=names, xlabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.invert_yaxis()
    fig.suptitle("Change versus tuned logistic regression with 95% paired bootstrap intervals")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("logistic", "gam", "forest", "xgboost"):
        parser.add_argument(f"--{name}-run", type=Path)
    args = parser.parse_args()
    paths = [
        getattr(args, f"{name}_run") or sorted(RESULTS.glob(f"*/{name}_metadata.json"))[-1].parent
        for name in ("logistic", "gam", "forest", "xgboost")
    ]
    predictions, provenance = load_comparison(*paths)
    with threadpool_limits(limits=1):
        point, intervals, n_draws = paired_bootstrap(predictions)
    destination = RESULTS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-comparison")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        predictions.to_parquet(stage / "oof_predictions.parquet", index=False)
        point.to_csv(stage / "performance.csv", index=False)
        intervals.to_csv(stage / "paired_intervals.csv", index=False)
        plot_changes(intervals, stage / "paired_performance_intervals.png")
        (stage / "comparison_metadata.json").write_text(json.dumps({
            "phase": 3, "split": "train", "pairs": len(predictions), "discussions": predictions["post_id"].nunique(),
            "draws": n_draws, "seed": paired.SEED, "reference": "M1", "primary_metric": "pairwise_accuracy",
            "interval": "paired 95% percentiles with fixed predictions and OP-discussion resampling",
            **provenance,
        }, indent=2) + "\n")
        stage.rename(destination)
    print(point.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))
    print(f"Saved paired classifier comparison to {destination}")


if __name__ == "__main__":
    main()
