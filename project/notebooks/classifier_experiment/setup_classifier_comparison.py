"""Freeze P6 inputs and verify the pair-symmetric evaluation protocol."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linguistic-features/models"))
from paired_model_comparison import DATA, IDENTIFIERS, input_fingerprint, paired
from train_p7_p6_plus_goemotions import P6_FEATURES, P6_RUN

RESULTS = DATA / "classifier-experiment"


def load_frozen_p6():
    path = P6_RUN / "oof_predictions.parquet"
    report = json.loads((P6_RUN / "results.json").read_text())
    if report["split"] != "train" or report["features"] != P6_FEATURES:
        raise ValueError("Expected the frozen P6 training feature set.")
    pairs = pd.read_parquet(path, columns=[*IDENTIFIERS, *P6_FEATURES, "p6_oof_probability"])
    assignments = DATA / "training_pair_assignments.parquet"
    pd.testing.assert_frame_equal(pairs[IDENTIFIERS], pd.read_parquet(assignments, columns=IDENTIFIERS))
    if (not pairs["pair_id"].is_unique or len(pairs) != 3451 or pairs["post_id"].nunique() != 2507
            or not pairs.groupby("post_id")["fold"].nunique().eq(1).all()
            or set(pairs["fold"]) != set(range(1, paired.FOLDS + 1))
            or set(pairs["a_wins"]) != {0, 1} or not np.isfinite(pairs[P6_FEATURES].to_numpy()).all()):
        raise ValueError("The archived pairs do not match the controlled experiment.")
    return pairs, {
        "p6_run": P6_RUN.name, "p6_source_sha256": input_fingerprint(path),
        "assignments_sha256": input_fingerprint(assignments),
    }


def mirrored_training(x, y):
    """Double only the fitting rows, preserving total sample weight per pair."""
    mirrored_x = pd.concat([x, -x], ignore_index=True)
    mirrored_y = np.concatenate([y, 1 - y])
    return mirrored_x, mirrored_y, np.full(len(mirrored_y), .5)


def paired_probabilities(model, x):
    forward = np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    reverse = np.asarray(model.predict_proba(-x)[:, 1], dtype=np.float64)
    return (forward + (1 - reverse)) / 2, forward, reverse


def reference_predictions(pairs):
    x = pairs[P6_FEATURES]
    y = pairs["a_wins"].to_numpy()
    result = pairs[IDENTIFIERS].assign(symmetric_lr=np.nan, raw_ab=np.nan, raw_ba=np.nan)
    reports = []
    for fold in range(1, paired.FOLDS + 1):
        validation = pairs["fold"].eq(fold)
        fit = ~validation
        if set(pairs.loc[fit, "post_id"]) & set(pairs.loc[validation, "post_id"]):
            raise ValueError("A discussion crosses fitting and validation.")
        train_x, train_y, weights = mirrored_training(x.loc[fit], y[fit])
        model = paired.make_paired_classifier().fit(
            train_x, train_y, logisticregression__sample_weight=weights,
        )
        final, forward, reverse = paired_probabilities(model, x.loc[validation])
        swapped, _, _ = paired_probabilities(model, -x.loc[validation])
        np.testing.assert_allclose(final + swapped, 1, atol=1e-14, rtol=0)
        result.loc[validation, ["symmetric_lr", "raw_ab", "raw_ba"]] = np.column_stack([final, forward, reverse])
        reports.append({
            "fold": fold, "training_pairs": int(fit.sum()), "fitting_rows": len(train_y),
            "validation_pairs": int(validation.sum()),
        })
    if result[["symmetric_lr", "raw_ab", "raw_ba"]].isna().any().any():
        raise ValueError("Each original pair must receive exactly one prediction.")
    return result, reports


def metrics(y, probabilities):
    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "pairwise_accuracy": accuracy_score(y, probabilities >= .5),
        "log_loss": log_loss(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
    }


def main():
    pairs, provenance = load_frozen_p6()
    with threadpool_limits(limits=1):
        result, fold_report = reference_predictions(pairs)
    y = pairs["a_wins"]
    report = {
        "phase": 1, "split": "train", "pairs": len(pairs), "discussions": pairs["post_id"].nunique(),
        "features": P6_FEATURES, "folds": fold_report, "seed_for_subsequent_tuning": paired.SEED,
        "diagnostic_lr_C": 1, "weight_per_orientation": .5,
        "archived_lr": metrics(y, pairs["p6_oof_probability"]),
        "symmetric_lr": metrics(y, result["symmetric_lr"]),
        "raw_pair_order_error": float((result["raw_ab"] + result["raw_ba"] - 1).abs().mean()),
        **provenance,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    destination = RESULTS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        pairs.to_parquet(stage / "frozen_p6_training_pairs.parquet", index=False)
        result.to_parquet(stage / "setup_oof_predictions.parquet", index=False)
        report["frozen_pairs_sha256"] = input_fingerprint(stage / "frozen_p6_training_pairs.parquet")
        (stage / "setup_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(destination)
    print(pd.DataFrame([report["archived_lr"], report["symmetric_lr"]],
                       index=["Archived P6", "Symmetric LR (C=1)"]).round(6).to_string())
    print(f"Saved classifier setup to {destination}")


if __name__ == "__main__":
    main()
