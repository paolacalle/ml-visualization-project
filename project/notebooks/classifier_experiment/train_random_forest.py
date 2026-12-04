"""Tune a pair-symmetric random forest on the frozen nested P6 folds."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import (
    IDENTIFIERS, RESULTS, input_fingerprint, metrics, mirrored_training, paired, paired_probabilities,
)

GRID = {"n_estimators": [200, 500], "max_depth": [3, 5, 10, None], "min_samples_leaf": [5, 10, 20]}
N_CANDIDATES = 8


def load_nested_design(logistic_run):
    logistic = json.loads((logistic_run / "logistic_metadata.json").read_text())
    setup_run = RESULTS / logistic["setup_run"]
    setup = json.loads((setup_run / "setup_metadata.json").read_text())
    source = setup_run / "frozen_p6_training_pairs.parquet"
    digest = input_fingerprint(source)
    if logistic["split"] != "train" or digest != setup["frozen_pairs_sha256"] or digest != logistic["frozen_pairs_sha256"]:
        raise ValueError("Expected the verified training inputs used for M1 and M2.")
    inner_path = logistic_run / "inner_fold_assignments.parquet"
    provenance = {
        "setup_run": setup_run.name, "logistic_run": logistic_run.name,
        "frozen_pairs_sha256": digest, "inner_folds_sha256": input_fingerprint(inner_path),
    }
    return pd.read_parquet(source), setup["features"], pd.read_parquet(inner_path), provenance


def align_inner_folds(train_pairs, check_pairs, inner_partitions, outer_fold):
    inner = inner_partitions.loc[inner_partitions["outer_fold"].eq(outer_fold)].set_index("pair_id")
    if not inner.index.is_unique or set(inner.index) != set(train_pairs["pair_id"]):
        raise ValueError("The saved inner folds must cover exactly the outer fitting pairs.")
    inner = inner.loc[train_pairs["pair_id"]]
    if (not np.array_equal(inner["post_id"], train_pairs["post_id"])
            or set(inner["inner_fold"]) != {1, 2, 3}
            or not inner.groupby("post_id")["inner_fold"].nunique().eq(1).all()
            or set(train_pairs["post_id"]) & set(check_pairs["post_id"])):
        raise ValueError("Invalid nested discussion assignments.")
    return inner["inner_fold"].to_numpy()


def tune_tree(x, y, inner, configurations, fit_model):
    results = []
    for index, parameters in enumerate(configurations, 1):
        probability = np.full(len(y), np.nan)
        for fold in sorted(np.unique(inner)):
            check = inner == fold
            model = fit_model(x.loc[~check], y[~check], parameters)
            probability[check] = paired_probabilities(model, x.loc[check])[0]
        results.append({"candidate": index, **parameters, **metrics(y, probability)})
    best = max(results, key=lambda row: (row["pairwise_accuracy"], row["roc_auc"], -row["candidate"]))
    return best, results


def evaluate_tree(pairs, features, inner_partitions, configurations, fit_model, name):
    x = pairs[features]
    y = pairs["a_wins"].to_numpy()
    result = pairs[IDENTIFIERS].assign(**{name: np.nan, f"{name}_raw_ab": np.nan, f"{name}_raw_ba": np.nan})
    reports, tuning = [], []
    for fold in sorted(pairs["fold"].unique()):
        check = pairs["fold"].eq(fold)
        train = ~check
        inner = align_inner_folds(pairs.loc[train], pairs.loc[check], inner_partitions, fold)

        started = perf_counter()
        train_x, train_y = x.loc[train], y[train]
        best, candidates = tune_tree(train_x, train_y, inner, configurations, fit_model)
        tuning.extend({"outer_fold": fold, "selected": row is best, **row} for row in candidates)
        params = configurations[best["candidate"] - 1]
        model = fit_model(train_x, train_y, params)
        seconds = perf_counter() - started

        final, forward, reverse = paired_probabilities(model, x.loc[check])
        np.testing.assert_allclose(final + paired_probabilities(model, -x.loc[check])[0], 1, atol=1e-14, rtol=0)
        result.loc[check, [name, f"{name}_raw_ab", f"{name}_raw_ba"]] = np.column_stack([final, forward, reverse])
        train_probability = paired_probabilities(model, train_x)[0]
        reports.append({
            "model": name, "outer_fold": fold, "candidate": best["candidate"], **params,
            "training_accuracy": float(((train_probability >= .5) == train_y).mean()),
            "raw_pair_order_error": float(np.abs(forward + reverse - 1).mean()),
            "fit_and_tuning_seconds": seconds, **metrics(y[check], final),
        })
        print(f"Finished {name} outer fold {fold} in {seconds:.1f}s", flush=True)
    if not np.isfinite(result[[name, f"{name}_raw_ab", f"{name}_raw_ba"]]).all().all():
        raise ValueError(f"Missing {name} probabilities.")
    return result, pd.DataFrame([{"model": name, **metrics(y, result[name])}]), pd.DataFrame(reports), pd.DataFrame(tuning)


def fit_forest(x, y, parameters, jobs=4):
    train_x, train_y, weights = mirrored_training(x, y)
    model = RandomForestClassifier(random_state=paired.SEED, n_jobs=jobs, **parameters)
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
            pairs, features, inner, configurations, lambda x, y, params: fit_forest(x, y, params, args.jobs), "M4",
        )
    destination = RESULTS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-forest")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        predictions.to_parquet(stage / "oof_predictions.parquet", index=False)
        performance.to_csv(stage / "performance.csv", index=False)
        folds.to_csv(stage / "outer_folds.csv", index=False)
        tuning.to_csv(stage / "inner_tuning.csv", index=False)
        (stage / "forest_metadata.json").write_text(json.dumps({
            "phase": 2, "split": "train", "model": "M4", "seed": paired.SEED, "jobs": args.jobs,
            "features": features, "search_space": GRID, "sampled_configurations": configurations,
            "selection": "pooled inner accuracy, then ROC-AUC, then seeded candidate order",
            **provenance,
        }, indent=2) + "\n")
        stage.rename(destination)
    print(performance.round(6).to_string(index=False))
    print(folds.round(6).to_string(index=False))
    print(f"Saved nested forest comparison to {destination}")


if __name__ == "__main__":
    main()
