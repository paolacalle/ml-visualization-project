"""Tune pair-symmetric linear and interaction logistic models on the frozen P6 folds."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import (
    IDENTIFIERS, RESULTS, input_fingerprint, metrics, mirrored_training, paired, paired_probabilities,
)


REGULARIZATION = (.01, .1, 1, 10)
INNER_FOLDS = 3


def signed_interactions(x):
    """Modulate a signed feature difference by the magnitude of a different one."""
    absolute = x.abs()
    terms = {
        f"{first} × abs({second})": x[first] * absolute[second]
        for first in x for second in x if first != second
    }
    return x.join(pd.DataFrame(terms, index=x.index))


def inner_partitions(pairs):
    cv = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=paired.SEED)
    return list(cv.split(pairs, pairs["a_wins"], groups=pairs["post_id"]))


def fit_logistic(x, y, penalty):
    fit_x, fit_y, weights = mirrored_training(x, y)
    model = paired.make_paired_classifier().set_params(logisticregression__C=penalty)
    return model.fit(fit_x, fit_y, logisticregression__sample_weight=weights)


def tune_penalty(x, y, splits):
    candidates = []
    for penalty in REGULARIZATION:
        predictions = np.full(len(y), np.nan)
        for train, validation in splits:
            model = fit_logistic(x.iloc[train], y[train], penalty)
            predictions[validation] = paired_probabilities(model, x.iloc[validation])[0]
        result = metrics(y, predictions)
        candidates.append({"C": penalty, **result})
    choice = max(candidates, key=lambda row: (row["pairwise_accuracy"], row["roc_auc"], -row["C"]))
    return choice["C"], candidates


def train_variants(pairs, features):
    # The interaction map is row-wise. Scaling is fit separately in each fitting partition.
    original = pairs[features]
    interaction = signed_interactions(original)
    np.testing.assert_allclose(signed_interactions(-original), -interaction, atol=0, rtol=0)
    representations = {"M1": original, "M2": interaction}
    outcome = pairs["a_wins"].to_numpy()
    oof = pairs[IDENTIFIERS].copy()
    tuning, reports, partitions = [], [], []
    for fold in range(1, paired.FOLDS + 1):
        validation = pairs["fold"].eq(fold)
        train = ~validation
        fitting = pairs.loc[train].reset_index(drop=True)
        splits = inner_partitions(fitting)
        parts = fitting[["pair_id", "post_id"]].assign(outer_fold=fold, inner_fold=0)
        for number, (fit, check) in enumerate(splits, 1):
            if set(fitting.iloc[fit]["post_id"]) & set(fitting.iloc[check]["post_id"]):
                raise ValueError("A discussion crosses an inner training and validation partition.")
            parts.loc[check, "inner_fold"] = number
        if (parts["inner_fold"] == 0).any():
            raise ValueError("Every outer training pair must receive an inner validation fold.")
        partitions.append(parts)
        for name, design in representations.items():
            started = perf_counter()
            train_x, train_y = design.loc[train], outcome[train]
            penalty, candidates = tune_penalty(train_x, train_y, splits)
            tuning.extend({"model": name, "outer_fold": fold, "selected": row["C"] == penalty, **row}
                          for row in candidates)
            model = fit_logistic(train_x, train_y, penalty)
            seconds = perf_counter() - started
            validation_x = design.loc[validation]
            final, forward, reverse = paired_probabilities(model, validation_x)
            np.testing.assert_allclose(final + paired_probabilities(model, -validation_x)[0], 1, atol=1e-14, rtol=0)
            oof.loc[validation, [name, f"{name}_raw_ab", f"{name}_raw_ba"]] = np.column_stack([final, forward, reverse])
            training = paired_probabilities(model, train_x)[0]
            reports.append({
                "model": name, "outer_fold": fold, "selected_C": penalty, "features": design.shape[1],
                "training_accuracy": float(((training >= .5) == train_y).mean()),
                "raw_pair_order_error": float(np.abs(forward + reverse - 1).mean()),
                "fit_and_tuning_seconds": seconds, **metrics(outcome[validation], final),
            })
    if not np.isfinite(oof[["M1", "M2"]]).all().all():
        raise ValueError("Missing original-pair predictions.")
    performance = pd.DataFrame([{"model": name, **metrics(outcome, oof[name])} for name in representations])
    return oof, performance, pd.DataFrame(tuning), pd.DataFrame(reports), pd.concat(partitions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-run", type=Path)
    args = parser.parse_args()
    setup_run = args.setup_run or sorted(RESULTS.glob("*/setup_metadata.json"))[-1].parent
    setup = json.loads((setup_run / "setup_metadata.json").read_text())
    source = setup_run / "frozen_p6_training_pairs.parquet"
    if (setup["phase"], setup["split"]) != (1, "train") or input_fingerprint(source) != setup["frozen_pairs_sha256"]:
        raise ValueError("Expected the verified Phase 1 training data.")
    pairs = pd.read_parquet(source)
    with threadpool_limits(limits=1):
        oof, performance, tuning, folds, partitions = train_variants(pairs, setup["features"])

    destination = RESULTS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-logistic")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        oof.to_parquet(stage / "oof_predictions.parquet", index=False)
        partitions.to_parquet(stage / "inner_fold_assignments.parquet", index=False)
        performance.to_csv(stage / "performance.csv", index=False)
        tuning.to_csv(stage / "inner_tuning.csv", index=False)
        folds.to_csv(stage / "outer_folds.csv", index=False)
        (stage / "logistic_metadata.json").write_text(json.dumps({
            "phase": 2, "split": "train", "setup_run": setup_run.name,
            "frozen_pairs_sha256": setup["frozen_pairs_sha256"], "seed": paired.SEED,
            "pairs": len(pairs), "discussions": pairs["post_id"].nunique(), "inner_folds": INNER_FOLDS,
            "penalty_candidates": REGULARIZATION,
            "selection": "pooled inner accuracy, then pooled inner ROC-AUC, then smaller C",
            "interaction_basis": "x_i times abs(x_j) for all ordered i != j, alongside original main effects",
        }, indent=2) + "\n")
        stage.rename(destination)
    print(performance.round(6).to_string(index=False))
    fields = ["model", "outer_fold", "selected_C", "features", "training_accuracy", "pairwise_accuracy"]
    print(folds[fields].round(6).to_string(index=False))
    print(f"Saved nested logistic comparison to {destination}")


if __name__ == "__main__":
    main()
