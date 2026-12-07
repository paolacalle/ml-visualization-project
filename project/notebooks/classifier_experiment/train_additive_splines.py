"""Fit a pair-symmetric logistic GAM on the frozen nested evaluation folds."""

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import IDENTIFIERS, RESULTS, input_fingerprint, metrics, mirrored_training, paired_probabilities

SPLINE_COUNTS = (5, 10, 20)
ROUGHNESS = (.1, 1., 10.)


class AdditiveSplineLogistic:
    """Linear main effects plus odd cubic spline deviations for continuous inputs."""

    def __init__(self, n_splines, roughness):
        self.n_splines = n_splines
        self.roughness = roughness

    def fit(self, x, y, weights):
        self.scaler = StandardScaler().fit(x)
        self.smooth_mask = x.nunique().to_numpy() > 3
        scaled = self.scaler.transform(x)
        continuous = scaled[:, self.smooth_mask]
        self.splines = SplineTransformer(
            n_knots=self.n_splines - 2, degree=3, extrapolation="linear", include_bias=True,
        ).fit(continuous)
        basis = self.odd_basis(continuous)
        self.linear_projection = np.einsum("ij,ijk->jk", continuous, basis) / (continuous ** 2).sum(axis=0)[:, None]

        # Whitening the basis turns logistic ridge into ridge plus a second-difference penalty.
        difference = np.diff(np.eye(self.n_splines), n=2, axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.eye(self.n_splines) + self.roughness * (difference.T @ difference))
        self.penalty_transform = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        self.model = LogisticRegression(C=1, max_iter=1000).fit(self.transform(x), y, sample_weight=weights)
        return self

    def odd_basis(self, continuous):
        basis = (self.splines.transform(continuous) - self.splines.transform(-continuous)) / 2
        return basis.reshape(len(continuous), continuous.shape[1], self.n_splines)

    def transform(self, x):
        scaled = self.scaler.transform(x)
        continuous = scaled[:, self.smooth_mask]
        deviations = self.odd_basis(continuous) - continuous[:, :, None] * self.linear_projection
        return np.column_stack([scaled, (deviations @ self.penalty_transform).reshape(len(x), -1)])

    def predict_proba(self, x):
        return self.model.predict_proba(self.transform(x))


def fit_model(x, y, n_splines, roughness):
    train_x, train_y, weights = mirrored_training(x, y)
    return AdditiveSplineLogistic(n_splines, roughness).fit(train_x, train_y, weights)


def tune_model(x, y, inner):
    candidates = []
    for n_splines, roughness in product(SPLINE_COUNTS, ROUGHNESS):
        predictions = np.full(len(y), np.nan)
        for fold in sorted(np.unique(inner)):
            check = inner == fold
            model = fit_model(x.loc[~check], y[~check], n_splines, roughness)
            predictions[check] = paired_probabilities(model, x.loc[check])[0]
        candidates.append({"n_splines": n_splines, "roughness": roughness, **metrics(y, predictions)})
    choice = max(candidates, key=lambda row: (
        row["pairwise_accuracy"], row["roc_auc"], -row["n_splines"], row["roughness"],
    ))
    return choice, candidates


def evaluate(pairs, features, inner_partitions):
    outcome = pairs["a_wins"].to_numpy()
    x = pairs[features]
    oof = pairs[IDENTIFIERS].assign(M3=np.nan, M3_raw_ab=np.nan, M3_raw_ba=np.nan)
    fold_reports, tuning = [], []
    for fold in sorted(pairs["fold"].unique()):
        check = pairs["fold"].eq(fold)
        train = ~check
        train_pairs = pairs.loc[train]
        inner = inner_partitions.loc[inner_partitions["outer_fold"].eq(fold)].set_index("pair_id")
        if not inner.index.is_unique or set(inner.index) != set(train_pairs["pair_id"]):
            raise ValueError("The saved inner fold must cover precisely the outer fitting pairs.")
        inner = inner.loc[train_pairs["pair_id"]].reset_index(drop=True)
        if (not np.array_equal(inner["post_id"], train_pairs["post_id"])
                or set(inner["inner_fold"]) != {1, 2, 3}
                or not inner.groupby("post_id")["inner_fold"].nunique().eq(1).all()
                or set(train_pairs["post_id"]) & set(pairs.loc[check, "post_id"])):
            raise ValueError("Invalid nested discussion assignments.")

        started = perf_counter()
        train_x, train_y = x.loc[train], outcome[train]
        choice, candidates = tune_model(train_x, train_y, inner["inner_fold"].to_numpy())
        tuning.extend({"outer_fold": fold, "selected": row is choice, **row} for row in candidates)
        model = fit_model(train_x, train_y, choice["n_splines"], choice["roughness"])
        seconds = perf_counter() - started
        validation = x.loc[check]
        p, forward, reverse = paired_probabilities(model, validation)
        np.testing.assert_allclose(p + paired_probabilities(model, -validation)[0], 1, atol=1e-14, rtol=0)
        oof.loc[check, ["M3", "M3_raw_ab", "M3_raw_ba"]] = np.column_stack([p, forward, reverse])
        training_probability = paired_probabilities(model, train_x)[0]
        fold_reports.append({
            "model": "M3", "outer_fold": fold, "selected_splines": choice["n_splines"],
            "selected_roughness": choice["roughness"],
            "smooth_features": " | ".join(x.columns[model.smooth_mask]),
            "training_accuracy": float(((training_probability >= .5) == train_y).mean()),
            "raw_pair_order_error": float(np.abs(forward + reverse - 1).mean()),
            "fit_and_tuning_seconds": seconds, **metrics(outcome[check], p),
        })
    performance = pd.DataFrame([{"model": "M3", **metrics(outcome, oof["M3"])}])
    return oof, performance, pd.DataFrame(fold_reports), pd.DataFrame(tuning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logistic-run", type=Path)
    args = parser.parse_args()
    logistic_run = args.logistic_run or sorted(RESULTS.glob("*/logistic_metadata.json"))[-1].parent
    logistic = json.loads((logistic_run / "logistic_metadata.json").read_text())
    setup_run = RESULTS / logistic["setup_run"]
    setup = json.loads((setup_run / "setup_metadata.json").read_text())
    source = setup_run / "frozen_p6_training_pairs.parquet"
    digest = input_fingerprint(source)
    if logistic["split"] != "train" or digest != setup["frozen_pairs_sha256"] or digest != logistic["frozen_pairs_sha256"]:
        raise ValueError("Expected the same verified training data and tuning protocol as M1 and M2.")
    inner_path = logistic_run / "inner_fold_assignments.parquet"
    with threadpool_limits(limits=1):
        oof, performance, folds, tuning = evaluate(pd.read_parquet(source), setup["features"], pd.read_parquet(inner_path))

    destination = RESULTS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-gam")
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary)
        oof.to_parquet(stage / "oof_predictions.parquet", index=False)
        performance.to_csv(stage / "performance.csv", index=False)
        folds.to_csv(stage / "outer_folds.csv", index=False)
        tuning.to_csv(stage / "inner_tuning.csv", index=False)
        (stage / "gam_metadata.json").write_text(json.dumps({
            "phase": 2, "split": "train", "setup_run": setup_run.name, "logistic_run": logistic_run.name,
            "frozen_pairs_sha256": digest, "inner_folds_sha256": input_fingerprint(inner_path),
            "spline_candidates": SPLINE_COUNTS, "roughness_candidates": ROUGHNESS,
            "selection": "pooled inner accuracy, then ROC-AUC, then fewer splines, then stronger smoothing",
            "basis": "odd cubic splines orthogonalized against each linear main effect",
            "penalty": "unit ridge plus candidate-weighted second differences among spline coefficients",
        }, indent=2) + "\n")
        stage.rename(destination)
    print(performance.round(6).to_string(index=False))
    fields = ["outer_fold", "selected_splines", "selected_roughness", "training_accuracy", "pairwise_accuracy"]
    print(folds[fields].round(6).to_string(index=False))
    print(f"Saved nested GAM comparison to {destination}")


if __name__ == "__main__":
    main()
