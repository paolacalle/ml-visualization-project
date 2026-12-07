"""Tune pair-symmetric XGBoost on the same nested P6 folds as M1–M4."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits
import xgboost

from setup_classifier_comparison import RESULTS, mirrored_training, paired
from train_random_forest import evaluate_tree, load_nested_design

GRID = {
    "max_depth": [2, 3, 5],
    "learning_rate": [.01, .05, .10],
    "n_estimators": [100, 300, 500],
    "subsample": [.8, 1.],
}
N_CANDIDATES = 12


def fit_xgboost(x, y, parameters, jobs=4):
    train_x, train_y, weights = mirrored_training(x, y)
    model = xgboost.XGBClassifier(
        objective="binary:logistic", tree_method="hist", eval_metric="logloss",
        random_state=paired.SEED, n_jobs=jobs, **parameters,
    )
    return model.fit(train_x, train_y, sample_weight=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logistic-run", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    logistic_run = args.logistic_run or sorted(RESULTS.glob("*/logistic_metadata.json"))[-1].parent
    pairs, features, inner, provenance = load_nested_design(logistic_run)
    configurations = list(ParameterSampler(GRID, n_iter=N_CANDIDATES, random_state=paired.SEED))

    with threadpool_limits(limits=1):
        predictions, performance, folds, tuning = evaluate_tree(
            pairs, features, inner, configurations, lambda x, y, params: fit_xgboost(x, y, params, args.jobs), "M5",
        )

    destination = RESULTS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-xgboost")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        predictions.to_parquet(stage / "oof_predictions.parquet", index=False)
        performance.to_csv(stage / "performance.csv", index=False)
        folds.to_csv(stage / "outer_folds.csv", index=False)
        tuning.to_csv(stage / "inner_tuning.csv", index=False)
        (stage / "xgboost_metadata.json").write_text(json.dumps({
            "phase": 2, "split": "train", "model": "M5", "xgboost_version": xgboost.__version__,
            "seed": paired.SEED, "jobs": args.jobs, "features": features, "tree_method": "hist",
            "search_space": GRID, "sampled_configurations": configurations,
            "selection": "pooled inner accuracy, then ROC-AUC, then seeded candidate order",
            **provenance,
        }, indent=2) + "\n")
        stage.rename(destination)
    print(performance.round(6).to_string(index=False))
    print(folds.round(6).to_string(index=False))
    print(f"Saved nested XGBoost comparison to {destination}")


if __name__ == "__main__":
    main()
