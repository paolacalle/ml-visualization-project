"""Evaluate H2/H3 ensembles on archived training folds without reading held-out outcomes."""

import argparse
from dataclasses import dataclass
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from audit_argumentative_discovery import reply_linguistics
from config_loader import load_yaml
from evaluate_argument_length_regimes import CONFIG as LENGTH_REGIMES
from evaluate_full_gemini import P6, compare, fit_classifier, load_training
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, input_fingerprint
from freeze_heldout_models import annotation_design, designs, fit_transforms, pair_keys
from prepare_heldout_extraction import FULL, HELDOUT
from evaluate_argument_length_sensitivity import CONFIG as SPLINE_CONFIG

POLICY = "gemini_complete"
BASE = ("H2", "H3", "H10")
ENSEMBLES = {
    "E0": "Equal-weight averaging",
    "E1": "Learned static probability weighting",
    "E2": "Regularized logit stacking",
    "E3": "Adaptive weighting · length",
    "E4": "Adaptive weighting · length and confidence",
    "E5": "Adaptive weighting · length, confidence and reliability",
    "E6": "Hard selection · raw confidence",
    "E7": "Hard selection · calibrated confidence",
    "E8": "Hard selection · learned confidence multipliers",
}
HARD = ("E6", "E7", "E8")
CONFIDENCE_TIE = 1e-12
LOG2_RATIOS = np.linspace(-2, 2, 33)
LENGTH = ("mean_log_word_count", "min_log_word_count", "abs_log_word_count_difference")
CONFIDENCE = ("h2_confidence", "h3_confidence", "base_probability_gap")
RELIABILITY = ("mean_valid_gemini_runs", "min_valid_gemini_runs", "gemini_quality_run_sd", "cross_annotator_quality_agreement",
               "abs_reasoning_development_difference", "abs_evidence_integration_difference", "abs_op_relevance_difference")
GATES = {"E3": LENGTH, "E4": LENGTH + CONFIDENCE, "E5": LENGTH + CONFIDENCE + RELIABILITY}
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)
EPS = np.finfo(float).eps
TOLERANCE = 1e-10
QUALITY = ("reasoning_development", "evidence_integration", "op_relevance")
OUTPUT = FULL / "predictive/ensembles"


def side_keys(pairs, side):
    return pd.MultiIndex.from_arrays([pairs["post_id"], pairs[f"{side}_comment_id"]], names=REPLY_KEY)


def paired_inputs(pairs, numeric, frames, runs):
    """Construct only pre-outcome, side-invariant inputs, preserving unobserved reliability."""
    qa = list(QUALITY)
    gemini_runs = runs.loc[runs["model_name"].eq("gemini")]
    quality_runs = gemini_runs.set_index(REPLY_KEY).groupby(level=REPLY_KEY)[qa]
    valid_counts = gemini_runs.assign(valid=gemini_runs["status"].eq("success") &
                                     gemini_runs[frames["gemini"].columns].notna().any(axis=1))
    counts = valid_counts.set_index(REPLY_KEY).groupby(level=REPLY_KEY)["valid"].sum()
    variation = quality_runs.std(ddof=0).where(quality_runs.count().ge(2)).mean(axis=1)
    matched_quality = (frames["gemini"][qa] - frames["gpt"][qa]).abs()
    # All three archived ordinal quality scales run from 0 to 2.
    agreement = 1 - matched_quality.mean(axis=1) / 2
    for frame in (frames["gemini"], frames["gpt"]):
        if ((frame[qa] < 0) | (frame[qa] > 2)).any().any():
            raise ValueError("The ordinal quality scale changed.")
    keys_a, keys_b = (side_keys(pairs, side) for side in ("a", "b"))

    def values(feature):
        return feature.reindex(keys_a).to_numpy(), feature.reindex(keys_b).to_numpy()

    a, b = (np.log1p(count) for count in values(numeric["word_count"]))
    c, d = values(counts)
    v1, v2 = values(variation)
    g1, g2 = values(agreement)
    quality = {f"abs_{feature}_difference": np.abs(np.subtract(*values(frames["gemini"][feature])))
               for feature in QUALITY}
    return pd.DataFrame(dict(zip(LENGTH, ((a+b)/2, np.minimum(a, b), np.abs(a-b)), strict=True)) | {
        "mean_valid_gemini_runs": (c+d)/2, "min_valid_gemini_runs": np.minimum(c, d),
        "gemini_quality_run_sd": (v1+v2)/2, "cross_annotator_quality_agreement": (g1+g2)/2,
        **quality,
    }, index=pairs.index)


def gate_inputs(static, probabilities):
    p2, p3 = probabilities[:, 0], probabilities[:, 1]
    return static.assign(h2_confidence=np.abs(p2-0.5), h3_confidence=np.abs(p3-0.5),
                         base_probability_gap=np.abs(p2-p3))


def bce(y, p):
    p = np.clip(p, EPS, 1-EPS)
    return -np.mean(y*np.log(p) + (1-y)*np.log1p(-p))


def confidence_margins(probabilities):
    return np.abs(probabilities - 0.5)


def hard_select(probabilities, confidence):
    """Route to the original base probability, giving H2 priority at numeric ties."""
    choose_h3 = confidence[:, 1] - confidence[:, 0] > CONFIDENCE_TIE
    return probabilities[np.arange(len(probabilities)), choose_h3.astype(int)], choose_h3


def calibrated_probabilities(probabilities, slopes):
    return expit(logit(np.clip(probabilities, EPS, 1-EPS)) * slopes)


def fit_calibration(probabilities, y):
    """Fit a positive logit slope per base model with a fixed zero intercept."""
    slopes = []
    for column in probabilities.T:
        scores = logit(np.clip(column, EPS, 1-EPS))
        objective = lambda slope: bce(y, expit(slope * scores))
        bounds = (0.05, 20.0)
        result = minimize_scalar(objective, bounds=bounds, method="bounded", options={"xatol": 1e-10})
        if not result.success:
            raise RuntimeError(f"Confidence calibration failed: {result.message}")
        slopes.append(min((*bounds, result.x), key=objective))
    return np.asarray(slopes)


def confidence_multipliers(log2_ratio):
    # A common scale cancels in hard selection. Fix the geometric mean at one.
    return np.exp2(np.array([-log2_ratio, log2_ratio]) / 2)


def tune_confidence_multipliers(inputs, inner, outer):
    rows, losses = [], []
    for ratio in LOG2_RATIOS:
        multipliers = confidence_multipliers(ratio)
        split_losses = []
        for fold, (_, validation) in enumerate(inner, 1):
            probabilities = inputs.loc[validation.index].to_numpy()
            p, _ = hard_select(probabilities, confidence_margins(probabilities) * multipliers)
            loss = bce(validation["a_wins"].to_numpy(), p)
            split_losses.append(loss)
            rows.append({"outer_fold": outer, "inner_fold": fold, "log2_h3_over_h2": ratio,
                         "validation_pairs": len(validation), "log_loss": loss})
        losses.append((float(np.mean(split_losses)), abs(ratio), ratio))
    return confidence_multipliers(min(losses)[2]), rows


def evaluate_confidence(train, test, inputs, probabilities, inner, outer):
    slopes = fit_calibration(inputs.to_numpy(), train["a_wins"].to_numpy())
    multipliers, tuning = tune_confidence_multipliers(inputs, inner, outer)
    calibrated = calibrated_probabilities(probabilities, slopes)
    reverse = 1 - probabilities
    reverse_calibrated = calibrated_probabilities(reverse, slopes)
    np.testing.assert_allclose(calibrated + reverse_calibrated, 1, atol=TOLERANCE, rtol=0)
    margins = confidence_margins(probabilities)
    reverse_margins = confidence_margins(reverse)
    scores = (margins, confidence_margins(calibrated), margins * multipliers)
    reverse_scores = (reverse_margins, confidence_margins(reverse_calibrated), reverse_margins * multipliers)
    identifiers = test[IDENTIFIERS + ["length_regime"]]
    parameters = {"logit_calibration_slope": slopes, "confidence_multiplier": multipliers}
    estimates, max_residual = {}, 0.
    for model, confidence, reversed_confidence in zip(HARD, scores, reverse_scores, strict=True):
        p, choose_h3 = hard_select(probabilities, confidence)
        reversed_p, reversed_choose_h3 = hard_select(reverse, reversed_confidence)
        np.testing.assert_array_equal(choose_h3, reversed_choose_h3)
        np.testing.assert_allclose(p + reversed_p, 1, atol=TOLERANCE, rtol=0)
        max_residual = max(max_residual, float(np.max(np.abs(p + reversed_p - 1))))
        estimates[model] = identifiers.assign(
            model=model, probability_a_wins=p, selected_base=np.where(choose_h3, "H3", "H2"),
            confidence_h2=confidence[:, 0], confidence_h3=confidence[:, 1],
            confidence_tie=np.abs(confidence[:, 1] - confidence[:, 0]) <= CONFIDENCE_TIE,
        )
    calibration = identifiers.assign(
        h2_raw=probabilities[:, 0], h3_raw=probabilities[:, 1],
        h2_calibrated=calibrated[:, 0], h3_calibrated=calibrated[:, 1],
    )
    coefficients = [{"outer_fold": outer, "parameter": parameter, "base_model": base, "value": float(value)}
                    for parameter, values in parameters.items() for base, value in zip(BASE[:2], values, strict=True)]
    return estimates, calibration, coefficients, tuning, max_residual


@dataclass
class GateTransform:
    median: pd.Series
    mean: pd.Series
    scale: pd.Series
    indicators: tuple
    dropped: tuple

    @classmethod
    def fit(cls, frame):
        median = frame.median()
        dropped = tuple(median[median.isna()].index)
        median = median.dropna()
        train = frame[median.index]
        filled = train.fillna(median)
        return cls(median, filled.mean(), filled.std(ddof=0).replace(0, 1),
                   tuple(train.columns[train.isna().any()]), dropped)

    def apply(self, frame):
        active = frame[self.median.index]
        values = (active.fillna(self.median) - self.mean) / self.scale
        indicators = active.loc[:, list(self.indicators)].isna().astype(float).add_suffix("__missing")
        return np.column_stack([np.ones(len(frame)), values, indicators])

    def names(self):
        return ["intercept", *self.median.index, *(name + "__missing" for name in self.indicators)]


@dataclass
class Fit:
    kind: str
    beta: np.ndarray
    diagnostics: dict
    transform: GateTransform | None = None

    def predict(self, probabilities, inputs):
        if self.kind == "logit":
            return expit(logit(np.clip(probabilities, EPS, 1-EPS)) @ self.beta), np.tile(self.beta, (len(inputs), 1))
        weight = expit(self.transform.apply(inputs) @ self.beta) if self.transform else np.full(len(inputs), self.beta[0])
        return probabilities[:, 0] + weight*(probabilities[:, 1] - probabilities[:, 0]), np.column_stack([1-weight, weight])

    def names(self):
        if self.transform:
            return self.transform.names()
        return ["logit_H2", "logit_H3"] if self.kind == "logit" else ["argumentative_weight"]


def fit_ensemble(model, probabilities, inputs, y, penalty=0):
    if model == "E0":
        return Fit("probability", np.array([0.5]), {"converged": True, "solver": "fixed", "iterations": 0, "message": ""})
    p2, p3 = probabilities.T
    diff = p3-p2
    if model == "E1":
        objective = lambda w: bce(y, p2 + w*diff)
        result = minimize_scalar(objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-10})
        weight = min((float(result.x), 0.0, 1.0), key=objective)
        if not result.success:
            raise RuntimeError(f"E1 optimizer failed: {result.message}")
        return Fit("probability", np.array([weight]), {"converged": True, "solver": "bounded", "iterations": result.nfev,
                                                     "message": str(result.message), "objective": objective(weight)})
    if model == "E2":
        x = logit(np.clip(probabilities, EPS, 1-EPS))

        def objective(beta):
            z = x @ beta
            return np.mean(np.logaddexp(0, z) - y*z) + penalty/2 * (beta @ beta), x.T @ (expit(z)-y)/len(y) + penalty*beta

        transform, start, kind = None, np.array([0.5, 0.5]), "logit"
        starts = [start]
        bounds = None
    else:
        transform = GateTransform.fit(inputs.loc[:, list(GATES[model])])
        x = transform.apply(inputs)
        kind = "probability"

        def objective(beta):
            weight = expit(x @ beta)
            prob = np.clip(p2 + weight*diff, EPS, 1-EPS)
            derivative = (prob-y)/(prob*(1-prob)) * diff*weight*(1-weight)
            shrinkage = np.r_[0., beta[1:]]
            return bce(y, prob) + penalty/2*(shrinkage @ shrinkage), x.T @ derivative/len(y) + penalty*shrinkage

        start = np.zeros(x.shape[1])
        static = fit_ensemble("E1", probabilities, inputs, y).beta[0]
        warm = start.copy()
        warm[0] = logit(np.clip(static, .0001, .9999))
        starts = [start, warm]
        bounds = [(-12, 12), *[(None, None)]*(x.shape[1]-1)]

    solutions = [minimize(objective, value, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-8}) for value in starts]
    converged = [result for result in solutions if result.success and np.isfinite(result.fun)]
    if not converged:
        raise RuntimeError(f"{model} optimizer failed: {[str(result.message) for result in solutions]}")
    result = min(converged, key=lambda item: item.fun)
    diagnostics = {"converged": True, "solver": "L-BFGS-B", "iterations": int(result.nit), "message": str(result.message),
                   "objective": float(result.fun), "starts": len(starts), "converged_starts": len(converged)}
    return Fit(kind, result.x, diagnostics, transform)


def load_inputs(training, frozen):
    manifest = json.loads((frozen / "model_manifest.json").read_text())
    config = manifest["model_selection"]
    if manifest["dataset_split"] != "train" or manifest["primary_policy"] != POLICY:
        raise ValueError("Expected a training-only Gemini-complete archive.")
    pairs, archive, _, eligible = load_training(training, P6, config)
    numeric, _ = reply_linguistics(pairs, archive, P6)
    pairs = pairs.loc[eligible].copy()
    if len(pairs) != 3053 or pairs.groupby("post_id")["fold"].nunique().gt(1).any():
        raise ValueError("The archived cohort or outer discussion folds changed.")
    frames = {name: pd.read_parquet(training / "analysis" / f"features_{name}_{count}.parquet").set_index(REPLY_KEY)
              for name, count in (("gemini", 3), ("gpt", 1))}
    argumentative, _ = annotation_design(pairs, numeric, frames, manifest["feature_groups"], fallback=False)
    if argumentative[manifest["feature_groups"]["all"]].isna().any().any():
        raise ValueError("The original Gemini-complete feature coverage changed.")
    runs = pd.read_parquet(training / "analysis/run_features.parquet")
    static = paired_inputs(pairs, numeric, frames, runs)
    swapped = pairs.assign(a_comment_id=pairs["b_comment_id"], b_comment_id=pairs["a_comment_id"])
    pd.testing.assert_frame_equal(static, paired_inputs(swapped, numeric, frames, runs))
    for side in ("a", "b"):
        pairs[f"{side}_word_count"] = numeric["word_count"].loc[side_keys(pairs, side)].to_numpy()
    short = pairs[["a_word_count", "b_word_count"]].lt(load_yaml(LENGTH_REGIMES)["short_word_threshold"])
    pairs["length_regime"] = np.select([short.all(axis=1), ~short.any(axis=1)], ["short_short", "long_long"], default="mixed")
    reference = pd.read_parquet(frozen / "training_oof_predictions.parquet", filters=[
        ("cohort", "=", POLICY), ("model", "in", list(BASE)),
    ])
    for name, block in reference.groupby("model"):
        if len(block) != len(pairs) or set(block["pair_id"]) != set(pairs.index):
            raise ValueError(f"The {name} archive has a different training population.")
        pd.testing.assert_frame_equal(block.set_index("pair_id", drop=False).loc[pairs.index, IDENTIFIERS], pairs[IDENTIFIERS])
        if block["baseline_fallback"].any():
            raise ValueError(f"Unexpected {name} fallback.")
    reference = reference.pivot(index="pair_id", columns="model", values="oof_probability_a_wins").loc[pairs.index, list(BASE)]
    splits = pd.read_parquet(frozen / "nested_inner_splits.parquet", filters=[("cohort", "=", POLICY)])
    settings = pd.read_parquet(frozen / "nested_tuning.parquet", filters=[
        ("cohort", "=", POLICY), ("model", "in", list(BASE)),
    ]).set_index(["outer_fold", "model"])
    if not settings.index.is_unique:
        raise ValueError("The archive has duplicate outer model settings.")
    spline = load_yaml(SPLINE_CONFIG)

    def make_design(fit, validation, names):
        if set(fit["post_id"]) & set(validation["post_id"]) or len(pair_keys(fit).intersection(pair_keys(validation))):
            raise ValueError("Discussion or reply crosses a fit/validation boundary.")
        return designs(pd.concat([fit, validation]), numeric, argumentative, manifest["feature_groups"],
                       manifest["p6_features"], fit_transforms(fit, numeric, spline), names=names)

    return pairs, numeric, frames, runs, static, make_design, reference, splits, settings, config


def archive_partitions(pairs, outer, splits):
    train, test = pairs.loc[pairs["fold"].ne(outer)], pairs.loc[pairs["fold"].eq(outer)]
    block = splits.loc[splits["outer_fold"].eq(outer)].set_index("pair_id")
    if not block.index.is_unique or set(block.index) != set(train.index) or not block.loc[train.index, "post_id"].eq(train["post_id"]).all():
        raise ValueError("Archived inner assignments differ from the outer training population.")
    inner = [(train.loc[block.loc[train.index, "inner_fold"].ne(fold)],
              train.loc[block.loc[train.index, "inner_fold"].eq(fold)]) for fold in sorted(block["inner_fold"].unique())]
    return train, test, inner


def prediction(fit, validation, design, config, specification):
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError("A base design contains a non-finite feature.")
    model = fit_classifier(design, fit, config, *specification)
    matrix = design.loc[validation.index]
    p = model.predict_proba(matrix)[:, 1]
    rev = model.predict_proba(-matrix)[:, 1]
    np.testing.assert_allclose(p + rev, 1., rtol=0, atol=1e-12)
    return p


def inner_base_scores(fit, validation, make_design, config):
    """Tune only inside the archived inner fit, then score its untouched validation."""
    cv = StratifiedGroupKFold(n_splits=config["inner_folds"], shuffle=True, random_state=config["seed"])
    subfolds = [(fit.iloc[t], fit.iloc[v]) for t, v in cv.split(fit, fit["a_wins"], fit["post_id"])]
    if len(set(fit["post_id"]) & set(validation["post_id"])):
        raise ValueError("An archived inner validation discussion leaked into base tuning.")
    models = BASE[:2]
    tables = [make_design(train, test, models) for train, test in subfolds]
    refit = make_design(fit, validation, models)
    scores = pd.DataFrame(index=fit.index, columns=models, dtype=float)
    result = pd.DataFrame(index=validation.index, columns=models, dtype=float)
    settings = {}
    for name in models:
        candidates = []
        for spec in product(config["penalties"], config["c_values"]):
            oof, losses = pd.Series(index=fit.index, dtype=float), []
            for (train, test), table in zip(subfolds, tables, strict=True):
                p = prediction(train, test, table[name], config, spec)
                losses.append(bce(test["a_wins"].to_numpy(), p))
                oof.loc[test.index] = p
            candidates.append((float(np.mean(losses)), spec, oof))
        loss, spec, oof = min(candidates, key=lambda item: item[0])
        scores[name] = oof
        result[name] = prediction(fit, validation, refit[name], config, spec)
        settings[name] = {"penalty": spec[0], "c": spec[1], "subfold_log_loss": loss}
    if scores.isna().any().any() or result.isna().any().any():
        raise ValueError("An inner base-model prediction is missing.")
    return scores, result, settings


def evaluate(pairs, static, make_design, archive, splits, settings, config, models):
    probabilities = pd.DataFrame(index=pairs.index, columns=[*BASE, *models], dtype=float)
    gating = pd.DataFrame(index=pairs.index, columns=[*LENGTH, *CONFIDENCE, *RELIABILITY], dtype=float)
    weight_rows, fit_rows, coef_rows, tuning_rows, split_rows = [], [], [], [], []
    routing_rows, calibration_rows, confidence_params, confidence_tuning = [], [], [], []
    soft_models = [name for name in models if name not in HARD]
    selected = [name for name in soft_models if name not in ("E0", "E1")]
    max_replay = max_reversal = 0.
    max_confidence_reversal = 0.
    for outer in sorted(pairs["fold"].unique()):
        train, test, inner = archive_partitions(pairs, outer, splits)
        print(f"Outer fold {outer}: {len(train)} training and {len(test)} untouched validation pairs.", flush=True)
        inputs = pd.DataFrame(index=train.index, columns=BASE[:2], dtype=float)
        for inner_fold, (fit, validation) in enumerate(inner, 1):
            sub_oof, val_scores, base_settings = inner_base_scores(fit, validation, make_design, config)
            inputs.loc[validation.index] = val_scores
            split_rows.append(validation[["pair_id", "post_id"]].assign(
                outer_fold=outer, inner_fold=inner_fold, H2=val_scores["H2"],
                H3=val_scores["H3"],
                h2_penalty=base_settings["H2"]["penalty"], h2_c=base_settings["H2"]["c"],
                h3_penalty=base_settings["H3"]["penalty"], h3_c=base_settings["H3"]["c"],
            ))
            training_gate = gate_inputs(static.loc[fit.index], sub_oof.to_numpy())
            validation_gate = gate_inputs(static.loc[validation.index], val_scores.to_numpy())
            for name, penalty in product(selected, PENALTIES):
                ensemble = fit_ensemble(name, sub_oof.to_numpy(), training_gate, fit["a_wins"].to_numpy(), penalty)
                p, _ = ensemble.predict(val_scores.to_numpy(), validation_gate)
                tuning_rows.append({
                    "outer_fold": outer, "inner_fold": inner_fold, "model": name, "penalty": penalty,
                    "fit_pairs": len(fit), "validation_pairs": len(validation),
                    "log_loss": bce(validation["a_wins"].to_numpy(), p), **ensemble.diagnostics,
                })
        if inputs.isna().any().any():
            raise ValueError("Every outer training pair must have an inner OOF prediction.")
        losses = pd.DataFrame([row for row in tuning_rows if row["outer_fold"] == outer])
        design = make_design(train, test, BASE)
        for name in BASE:
            setting = settings.loc[(outer, name), :]
            p = prediction(train, test, design[name], config, (setting["penalty"], setting["c"]))
            max_replay = max(max_replay, float(np.max(np.abs(p - archive.loc[test.index, name]))))
            np.testing.assert_allclose(p, archive.loc[test.index, name], atol=1e-12, rtol=0)
            probabilities.loc[test.index, name] = p

        p_train = inputs.to_numpy()
        p_test = probabilities.loc[test.index, list(BASE[:2])].to_numpy()
        g_train = gate_inputs(static.loc[train.index], p_train)
        g_test = gate_inputs(static.loc[test.index], p_test)
        reversed_gates = gate_inputs(static.loc[test.index], 1-p_test)
        np.testing.assert_allclose(g_test, reversed_gates, atol=1e-12, rtol=0, equal_nan=True)
        gating.loc[test.index] = g_test[gating.columns]
        for name in soft_models:
            penalty = 0.
            if name in selected:
                by_penalty = losses.loc[losses["model"].eq(name)].groupby("penalty")["log_loss"].mean()
                penalty = float(by_penalty.idxmin())
            ensemble = fit_ensemble(name, p_train, g_train, train["a_wins"].to_numpy(), penalty)
            p, weights = ensemble.predict(p_test, g_test)
            reversed_p, reversed_weights = ensemble.predict(1-p_test, reversed_gates)
            max_reversal = max(max_reversal, float(np.max(np.abs(p + reversed_p - 1))))
            np.testing.assert_allclose(p + reversed_p, 1., atol=TOLERANCE, rtol=0)
            np.testing.assert_allclose(weights, reversed_weights, atol=TOLERANCE, rtol=0)
            probabilities.loc[test.index, name] = p
            semantics = "logit_coefficients" if ensemble.kind == "logit" else "probability_weights"
            weight_rows.append(test[IDENTIFIERS].assign(
                length_regime=test["length_regime"], model=name, probability_a_wins=p,
                linguistic_weight=weights[:, 0], argumentative_weight=weights[:, 1], weight_kind=semantics,
            ))
            fit_rows.append({"outer_fold": outer, "model": name, "penalty": penalty, "training_pairs": len(train),
                             "validation_pairs": len(test), **ensemble.diagnostics})
            for feature, coefficient in zip(ensemble.names(), ensemble.beta, strict=True):
                row = {"model": name, "outer_fold": outer, "feature": feature, "coefficient": coefficient}
                transform = ensemble.transform
                if transform and feature in transform.median:
                    row.update(imputation_median=transform.median[feature], centering_mean=transform.mean[feature],
                               scaling_sd=transform.scale[feature])
                coef_rows.append(row)
            if ensemble.transform:
                for feature in ensemble.transform.dropped:
                    coef_rows.append({"model": name, "outer_fold": outer, "feature": feature, "coefficient": None,
                                      "dropped_no_training_observation": True})
        if "E6" in models:
            # Routing uses the sealed training OOF probabilities. The base refits above serve E0–E5.
            raw = archive.loc[test.index, list(BASE[:2])].to_numpy()
            routes, calibration, coefficients, tuning, reversal = evaluate_confidence(train, test, inputs, raw, inner, outer)
            max_confidence_reversal = max(max_confidence_reversal, reversal)
            calibration_rows.append(calibration)
            confidence_params.extend(coefficients)
            confidence_tuning.extend(tuning)
            for name, block in routes.items():
                routing_rows.append(block)
                probabilities.loc[test.index, name] = block["probability_a_wins"]
                weight_rows.append(block[IDENTIFIERS + ["length_regime", "model", "probability_a_wins"]].assign(
                    linguistic_weight=block["selected_base"].eq("H2").astype(float),
                    argumentative_weight=block["selected_base"].eq("H3").astype(float), weight_kind="hard_selection",
                ))
                solver = {"E6": "fixed raw margin", "E7": "bounded logit scaling", "E8": "inner grouped grid"}[name]
                fit_rows.append({"outer_fold": outer, "model": name, "training_pairs": 0 if name == "E6" else len(train),
                                 "validation_pairs": len(test), "solver": solver, "converged": True})
    if not np.isfinite(probabilities.to_numpy()).all() or not ((probabilities >= 0) & (probabilities <= 1)).all().all():
        raise ValueError("Every archived row needs one finite outer-validation probability per model.")
    outputs = {
        "pair_predictions": pairs[IDENTIFIERS + ["length_regime", "a_word_count", "b_word_count"]].join(probabilities),
        "gating_inputs": pairs[[name for name in IDENTIFIERS if name != "a_wins"] + ["length_regime"]].join(gating),
        "pair_weights": pd.concat(weight_rows, ignore_index=True),
        "fold_fits": pd.DataFrame(fit_rows),
        "gating_coefficients": pd.DataFrame(coef_rows),
        "regularization_tuning": pd.DataFrame(tuning_rows),
        "inner_oof_predictions": pd.concat(split_rows, ignore_index=True),
    }
    verification = {"max_archived_base_replay_error": max_replay, "max_complementarity_residual": max_reversal}
    if routing_rows:
        outputs.update(hard_selection=pd.concat(routing_rows, ignore_index=True),
                       confidence_calibration=pd.concat(calibration_rows, ignore_index=True),
                       confidence_parameters=pd.DataFrame(confidence_params), confidence_tuning=pd.DataFrame(confidence_tuning))
        verification["max_hard_selection_complementarity_residual"] = max_confidence_reversal
    return outputs, probabilities, verification


def assessment(pairs, scores, models):
    contrasts = [(model, ref, "base_reference") for model, ref in product(models, BASE)]
    contrasts += [(model, ref, "ensemble_comparison") for model, ref in
                  (("E3", "E1"), ("E4", "E1"), ("E5", "E1"), ("E4", "E3"), ("E5", "E4"), ("E7", "E6"), ("E8", "E6"))
                  if model in models and ref in models]
    disagreement = (scores["H2"] > .5) != (scores["H3"] > .5)
    disagreement &= scores["H2"].ne(.5) & scores["H3"].ne(.5)
    scopes = {"all": pd.Series(True, index=pairs.index),
              **{name: pairs["length_regime"].eq(name) for name in ("short_short", "mixed", "long_long")},
              "base_disagreement": disagreement}
    metrics, intervals, transition_rows = [], [], []
    correctness = scores.gt(.5).eq(pairs["a_wins"].astype(bool), axis=0).astype(float).mask(scores.eq(.5), .5)
    for scope, mask in scopes.items():
        estimates, bounds, _ = compare(pairs.loc[mask], scores.loc[mask], contrasts, cohort=scope,
                                      method="training_nested_oof", half_credit_ties=True)
        metrics.extend(estimates)
        intervals.extend(bounds)
        for model, ref, _ in contrasts:
            a, b = correctness.loc[mask, ref], correctness.loc[mask, model]
            category = np.select([a.eq(1)&b.eq(1), a.eq(0)&b.eq(0), a.eq(0)&b.eq(1), a.eq(1)&b.eq(0)],
                                 ["both_correct", "both_incorrect", "corrected", "introduced"], default="tie_involved")
            transition_rows.append(pairs.loc[mask, IDENTIFIERS].assign(cohort=scope, model=model, reference=ref,
                                   reference_credit=a, model_credit=b, transition=category))
    return {"performance": pd.DataFrame(metrics), "paired_intervals": pd.DataFrame(intervals),
            "prediction_transitions": pd.concat(transition_rows, ignore_index=True)}


def confidence_assessment(calibration, routing):
    raw = calibration.set_index("pair_id")[["h2_raw", "h3_raw"]]
    decisive = raw.ne(.5).all(axis=1) & raw["h2_raw"].gt(.5).ne(raw["h3_raw"].gt(.5))
    frequencies, curves = [], []
    edges = np.linspace(.5, 1, 11)
    for cohort, scope in (("all", routing), ("base_disagreement", routing.loc[routing["pair_id"].map(decisive)])):
        partitions = [("all", scope), *((str(fold), block) for fold, block in scope.groupby("fold"))]
        for fold, block in partitions:
            for model, group in block.groupby("model"):
                for base in BASE[:2]:
                    n = int(group["selected_base"].eq(base).sum())
                    frequencies.append({"cohort": cohort, "fold": fold, "model": model, "selected_base": base,
                                        "selected": n, "pairs": len(group), "selection_rate": n / len(group)})
    outcome = calibration["a_wins"].to_numpy()
    for base, kind in product(BASE[:2], ("raw", "calibrated")):
        p = calibration[f"{base.lower()}_{kind}"].to_numpy()
        c = .5 + confidence_margins(p)
        correct = np.where(p == .5, .5, (p > .5) == outcome)
        bins = np.minimum(np.searchsorted(edges, c, side="right") - 1, len(edges) - 2)
        for index, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            select = bins == index
            curves.append({"base_model": base, "kind": kind, "low": left, "high": right, "pairs": int(select.sum()),
                           "mean_confidence": float(c[select].mean()) if select.any() else None,
                           "accuracy": float(correct[select].mean()) if select.any() else None})
    return {"selection_frequency": pd.DataFrame(frequencies), "calibration_curves": pd.DataFrame(curves)}


def plot_calibration(output, curves):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 3.9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for ax, base in zip(axes, BASE[:2], strict=True):
        ax.plot([.5, 1], [.5, 1], color="#66727a", ls=":", label="Perfect calibration")
        for kind, style, color in [("raw", "--", "#365ba5"), ("calibrated", "-", "#127365")]:
            block = curves.loc[curves["base_model"].eq(base) & curves["kind"].eq(kind) & curves["pairs"].gt(0)]
            ax.plot(block["mean_confidence"], block["accuracy"], marker="o", ms=3, ls=style, color=color, label=kind.title())
        ax.set(xlim=(.5, 1.005), ylim=(.45, 1.01), xlabel="Predicted confidence", title=base)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Observed accuracy")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    figure.suptitle("Confidence calibration on archived outer validation folds", fontsize=12)
    figure.savefig(output / "calibration_curves.png", dpi=180)


def weight_diagnostics(weights, gates):
    gate_cols = list(LENGTH + CONFIDENCE + RELIABILITY)
    reports = weights.groupby(["model", "weight_kind", "fold", "length_regime"])["argumentative_weight"].agg(
        pairs="size", mean="mean", sd="std", min="min", p10=lambda value: value.quantile(.1), median="median",
        p90=lambda value: value.quantile(.9), max="max").reset_index()
    overall = weights.assign(length_regime="all").groupby(["model", "weight_kind", "fold", "length_regime"])["argumentative_weight"].agg(
        pairs="size", mean="mean", sd="std", min="min", p10=lambda value: value.quantile(.1), median="median",
        p90=lambda value: value.quantile(.9), max="max").reset_index()
    associations = []
    joined = weights.merge(gates[["pair_id", *gate_cols]].reset_index(drop=True), on="pair_id", validate="many_to_one")
    for (model, fold), group in joined.loc[joined["model"].isin(GATES)].groupby(["model", "fold"]):
        for feature in gate_cols:
            x = group[[feature, "argumentative_weight"]].dropna()
            ranking = x.rank()
            rho = ranking[feature].corr(ranking["argumentative_weight"]) if x.nunique().min() > 1 else np.nan
            associations.append({"model": model, "fold": fold, "gating_feature": feature, "pairs": len(x), "spearman_rho": rho})
    return {"weight_distributions": pd.concat([reports, overall], ignore_index=True),
            "weight_associations": pd.DataFrame(associations)}


def feature_audit(gate):
    return pd.DataFrame([{"feature": name, "pairs": len(gate), "observed": int(gate[name].notna().sum()),
                          "missing": int(gate[name].isna().sum()), "observed_zero": int(gate[name].eq(0).sum()),
                          "min": gate[name].min(), "max": gate[name].max()} for name in gate])


def write_report(path, outputs, verification, models):
    wide = outputs["performance"].pivot(index=["cohort", "model"], columns="metric", values="estimate")
    intervals = outputs["paired_intervals"].query("metric == 'log_loss' and cohort == 'all'")
    transitions = outputs["prediction_transitions"].groupby(
        ["cohort", "model", "reference", "transition"]).size()
    distribution = outputs["weight_distributions"]
    h2_weights = outputs["pair_weights"].groupby(["model", "fold"])["linguistic_weight"].mean()
    convergence = outputs["fold_fits"]
    audit = outputs["gating_availability"]
    associations = outputs["weight_associations"]
    lines = [
        "# Exploratory ensembles on archived training folds", "",
        "This report covers 3,053 Gemini-complete training pairs from 2,277 discussions and three archived outer folds. "
        "The primary criterion is log loss. Every table uses matched outer-validation predictions. "
        "The experiment used training inputs and archived training model settings. Held-out outcomes were outside the fitting and evaluation scope.", "",
        "For each outer fold, H2 and H3 were tuned within each archived inner-fit partition using three additional discussion-grouped splits. "
        "Its subfold OOF predictions fit ensemble candidates, and its untouched inner-validation predictions selected regularization by mean log loss. "
        "The final ensemble used pooled archived-inner OOF predictions from the outer training partition. "
        "H2, H3, and H10 were refitted with their archived outer settings and checked against the archived training OOF predictions.", "",
        "Intervals use 1,000 paired discussion bootstrap draws of the fixed outer predictions. "
        "They are nominal exploratory intervals and do not include training refit variability. Exact 50% predictions receive half accuracy credit. "
        "Transition tables keep tie-involved cases separate.", "",
        f"Maximum archived base replay error was {verification['max_archived_base_replay_error']:.3g}. "
        f"Maximum A/B ensemble complementarity residual was {verification['max_complementarity_residual']:.3g}.", "",
        "## Overall performance", "",
        "| Model | ROC-AUC | Pair accuracy | Log loss | Brier score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model in (*BASE, *models):
        row = wide.loc["all", model]
        lines.append(f"| {model} | {row['roc_auc']:.4f} | {row['pair_accuracy']:.2%} | {row['log_loss']:.5f} | {row['brier']:.5f} |")
    lines += ["", "## Paired log-loss differences and prediction changes", "",
              "Differences are ensemble minus reference. Negative values favor the ensemble.", "",
              "| Ensemble | Reference | Δ log loss | 95% interval | Corrected | Introduced | Tie involved |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for row in intervals.itertuples():
        nums = [transitions.get(("all", row.model, row.reference, category), 0)
                for category in ("corrected", "introduced", "tie_involved")]
        lines.append(f"| {row.model} | {row.reference} | {row.difference:+.5f} | "
                     f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}] | {nums[0]} | {nums[1]} | {nums[2]} |")
    lines += ["", "## Length regimes and decisive H2/H3 disagreements", "",
              "The archived short threshold is 100 words. The disagreement row includes pairs where H2 and H3 predicted different winners, with ties excluded.", "",
              "| Subgroup | Pairs | " + " | ".join((*BASE, *models)) + " |",
              "| --- | ---: | " + " | ".join(["---:"]*(len(BASE)+len(models))) + " |"]
    performance = outputs["performance"]
    for cohort in ("short_short", "mixed", "long_long", "base_disagreement"):
        n = performance.loc[performance["cohort"].eq(cohort), "pairs"].iloc[0]
        lines.append(f"| {cohort} | {n} | " + " | ".join(
            f"{wide.loc[cohort, model]['log_loss']:.5f}" for model in (*BASE, *models)) + " |")
    if "E6" in models:
        residual = verification["max_hard_selection_complementarity_residual"]
        lines += ["", "## Confidence-based hard selection", "",
                  "Each selector returns the original A-win probability from its chosen base model. E6 compares raw absolute margins "
                  "using the archived outer-fold probabilities. E7 fits a positive intercept-free logit slope for each model on inner OOF "
                  "training predictions and compares calibrated margins. E8 multiplies raw margins by two positive factors with geometric mean one. "
                  "It searches 33 H3-to-H2 ratios from 1/4 to 4 on the log2 scale and selects the lowest mean inner-fold log loss. "
                  "Tied validation losses prefer ratios closer to one. Confidence ties within 1e−12 select H2 for all three selectors.", "",
                  f"A/B reversal preserved every selected model and produced a maximum probability residual of {residual:.3g}.", "",
                  "| Model | H2 selected overall | H3 selected overall | H3 selected on disagreements | Disagreement accuracy | 95% interval |",
                  "| --- | ---: | ---: | ---: | ---: | --- |"]
        frequency = outputs["selection_frequency"].query("fold == 'all'").set_index(["cohort", "model", "selected_base"])
        disagreement_accuracy = performance.query("cohort == 'base_disagreement' and metric == 'pair_accuracy'").set_index("model")
        for model in BASE:
            row = disagreement_accuracy.loc[model]
            lines.append(f"| {model} | — | — | — | {row['estimate']:.2%} | [{row['ci_low']:.2%}, {row['ci_high']:.2%}] |")
        for model in HARD:
            rates = [frequency.loc[key, "selection_rate"] for key in
                     [("all", model, "H2"), ("all", model, "H3"), ("base_disagreement", model, "H3")]]
            row = disagreement_accuracy.loc[model]
            lines.append(f"| {model} | {rates[0]:.2%} | {rates[1]:.2%} | {rates[2]:.2%} | "
                         f"{row['estimate']:.2%} | [{row['ci_low']:.2%}, {row['ci_high']:.2%}] |")
        multipliers = outputs["confidence_parameters"].query("parameter == 'confidence_multiplier'").pivot(
            index="outer_fold", columns="base_model", values="value")
        ratios = multipliers["H3"] / multipliers["H2"]
        boundary = np.isclose(ratios, .25) | np.isclose(ratios, 4)
        lines += ["", "E8 selected H3-to-H2 confidence ratios of " + ", ".join(f"{ratio:.3f}" for ratio in ratios)
                  + f" across the three folds. {int(boundary.sum())} of these reached the edge of the search grid."]
        lines += ["", "### Base-model calibration curves", "",
                  "Confidence is the probability assigned to the model’s predicted side. The curves compare confidence and accuracy "
                  "within fixed-width bins across the untouched outer predictions. Calibrated confidence uses the slope learned in each outer training partition.", "",
                  "![Raw and calibrated confidence reliability curves for H2 and H3](calibration_curves.png)", ""]
    lines += ["", "## Reliability coverage and preprocessing", "",
              "Length uses log1p word count. Confidence uses the absolute margins of pairwise A-win probabilities. "
              "Gemini run counts use successful runs with a valid feature score. Within-Gemini variability is the mean population SD "
              "of the three ordinal quality scores where at least two valid runs exist. Cross-annotator agreement is one minus the mean "
              "absolute matched Gemini/GPT quality difference divided by two. Pair-level reliability summaries require observed estimates on both replies. "
              "Missing values remain missing in exports. Each fit learns its medians, scales, and missingness indicators from its training partition.", "",
              "| Candidate | Observed pairs | Missing pairs | Observed zeros |",
              "| --- | ---: | ---: | ---: |"]
    for row in audit.itertuples():
        lines.append(f"| {row.feature} | {row.observed} | {row.missing} | {row.observed_zero} |")
    lines += ["", "## Weights, stability, and convergence", "",
              "Probability-weighted ensembles use complementary H2 and H3 weights. E2 stores separate logit coefficients. E6–E8 store one-hot selections. "
              "The adaptive gate uses an intercept and L2-regularized slopes. The table describes model reliance on H3 in outer validation.", "",
              "| Model | Fold | Mean H2 | Mean H3 | H3 SD within fold | Selected penalty | Converged |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in distribution.query("length_regime == 'all'").itertuples():
        fit = convergence.loc[convergence["model"].eq(row.model) & convergence["outer_fold"].eq(row.fold)].iloc[0]
        penalty = f"{fit['penalty']:.4g}" if pd.notna(fit["penalty"]) else "—"
        lines.append(f"| {row.model} | {row.fold} | {h2_weights.loc[row.model, row.fold]:.4f} | {row.mean:.4f} | "
                     f"{row.sd:.4f} | {penalty} | {'Yes' if fit['converged'] else 'No'} |")
    lines += ["", "## Interpretation", ""]
    best = min(models, key=lambda model: wide.loc["all", model]["log_loss"])
    best_comparison = intervals.loc[intervals["model"].eq(best) & intervals["reference"].eq("H10")].iloc[0]
    lines.append(f"- {best} had the lowest ensemble log loss ({wide.loc['all', best]['log_loss']:.5f}). "
                 f"Its difference versus H10 was {best_comparison['difference']:+.5f} "
                 f"[{best_comparison['ci_low']:+.5f}, {best_comparison['ci_high']:+.5f}].")
    if "E6" in models:
        for model in ("E7", "E8"):
            row = intervals.loc[intervals["model"].eq(model) & intervals["reference"].eq("E6")].iloc[0]
            lines.append(f"- {model} changed log loss versus E6 by {row['difference']:+.5f} "
                         f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}].")
    if "E3" in models:
        adaptive = [model for model in models if model in GATES]
        for model in adaptive:
            row = intervals.loc[intervals["model"].eq(model) & intervals["reference"].eq("E1")].iloc[0]
            lines.append(f"- {model} changed log loss versus static E1 by {row['difference']:+.5f} "
                         f"with a 95% interval of [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}].")
        for model, feature in [("E3", "mean_log_word_count"), ("E5", "gemini_quality_run_sd")]:
            if model in models:
                rho = associations.loc[associations["model"].eq(model) & associations["gating_feature"].eq(feature), "spearman_rho"]
                spread = distribution.loc[distribution["model"].eq(model) & distribution["length_regime"].eq("all"), "sd"].max()
                lines.append(f"- {model} fold-wise Spearman correlations between H3 weight and `{feature}` were "
                             + ", ".join(f"{value:+.3f}" for value in rho)
                             + f". Its largest within-fold weight SD was {spread:.4f}.")
        if "E4" in models:
            row = intervals.loc[intervals["model"].eq("E4") & intervals["reference"].eq("E3")].iloc[0]
            lines.append(f"- Adding confidence in E4 changed log loss versus E3 by {row['difference']:+.5f} "
                         f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}].")
        if "E5" in models:
            row = intervals.loc[intervals["model"].eq("E5") & intervals["reference"].eq("E4")].iloc[0]
            lines.append(f"- Adding annotation features in E5 changed log loss versus E4 by {row['difference']:+.5f} "
                         f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}].")
    for name in models:
        corrected = transitions.get(("all", name, "H10", "corrected"), 0)
        introduced = transitions.get(("all", name, "H10", "introduced"), 0)
        lines.append(f"- {name} corrected {corrected} H10 errors and introduced {introduced} errors on cases H10 got right.")
    lines += ["", "The exploratory phase measures predictive reliance. Associations between inputs and weights can reflect correlated inputs "
              "and fold-specific estimates. Any later application to frozen held-out cases should be labeled post-hoc exploratory evaluation.", "",
              "Machine-readable tables include all subgroup metrics and intervals, fold fits, regularization candidates, "
              "gating inputs and coefficients, prediction transitions, pair weights, and weight summaries."]
    path.write_text("\n".join(lines) + "\n")


def export_visual_data(output, training, pairs, numeric, frames, runs, predictions, weights, models):
    groups = load_yaml(training / "protocol/config/features.yaml")["features"]
    counts = ["claim_count", "premise_count"]
    features = {"all": list(groups), "counts": counts,
                "strategies": [name for name, spec in groups.items() if spec["type"] == "binary"],
                "quality": list(QUALITY)}
    stored = pd.read_parquet(training / "prepared/extraction_inputs.parquet").set_index(REPLY_KEY)
    keys = pair_keys(pairs)
    numeric = numeric.loc[keys]
    prepared = stored.loc[keys]
    reply_scores = frames["gemini"].loc[keys]
    extraction = runs.set_index(REPLY_KEY).loc[keys].reset_index()
    annotation_schedule = {name: sorted(block["run_number"].unique().tolist())
                           for name, block in extraction.groupby("model_name")}
    posts, replies = {}, {}
    combined_runs = {}
    for (discussion, reply_id), block in extraction.groupby(REPLY_KEY, sort=False):
        prepared_row = prepared.loc[(discussion, reply_id)]
        posts[discussion] = prepared_row["op_text"]
        reply_data = {"text": prepared_row["reply_text"], "linguistic": numeric.loc[(discussion, reply_id)].to_dict(),
                      "runs": []}
        combined_runs[discussion, reply_id] = {}
        for _, run_row in block.sort_values(["model_name", "run_number"]).iterrows():
            annotator, number = run_row["model_name"], int(run_row["run_number"])
            entry = {"annotator": annotator, "number": number, "id": run_row["extraction_id"], "status": run_row["status"]}
            if entry["status"] == "success":
                observations = {feature: {"value": float(run_row[feature]), "status": "valid", "text": [], "nodes": []}
                                for feature in features["all"] if pd.notna(run_row[feature])}
                entry["features"] = observations
                if annotator == "gemini":
                    for feature in observations:
                        combined_runs[discussion, reply_id].setdefault(feature, []).append(number)
            reply_data["runs"].append(entry)
        replies.setdefault(discussion, {})[reply_id] = reply_data

    weight_index = weights.set_index(["pair_id", "model"])
    result = []
    model_names = {"H2": "Linguistic P6", "H3": "Argumentative only", "H10": "Linguistic and argumentative features", **ENSEMBLES}
    for row in pairs.itertuples():
        outcomes = bool(row.a_wins)
        estimates = {}
        for name, value in predictions.loc[row.pair_id].items():
            side = "a" if value > .5 else "b" if value < .5 else None
            estimate = {"a": value, "win": value if outcomes else 1-value, "side": side,
                        "credit": .5 if side is None else int((side == "a") == outcomes)}
            if name in models:
                weight = weight_index.loc[(row.pair_id, name), :]
                estimate.update(weightKind=weight["weight_kind"], weights=[
                    float(weight["linguistic_weight"]), float(weight["argumentative_weight"]),
                ])
            estimates[name] = estimate
        arguments = {}
        for feature in features["all"]:
            arguments[feature] = {}
            for side in ("a", "b"):
                key = row.post_id, getattr(row, side + "_comment_id")
                valid = combined_runs[key].get(feature, [])
                arguments[feature][side] = {"value": float(reply_scores.loc[key, feature]), "count": len(valid), "runs": valid}
        result.append({"id": row.pair_id, "discussion": row.post_id, "a": row.a_comment_id, "b": row.b_comment_id,
                       "aWins": outcomes, "regime": row.length_regime, "fold": row.fold, "predictions": estimates,
                       "argument": arguments})

    data = {"dataset": "train", "pairs": result, "posts": posts, "replies": replies,
            "featureGroups": features, "annotationSchedule": annotation_schedule, "tolerance": TOLERANCE,
            "demo": {"pair": result[0]["id"], "feature": ""}, "defaultModels": ["H2", "E1"],
            "models": [{"id": name, "label": model_names[name], "coverage": len(result)} for name in predictions.columns],
            "evaluationTotal": len(result), "policy": POLICY}
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    (output / "visualization.json.gz").write_bytes(gzip.compress(content, mtime=0))


def run(training, frozen, output, audit_only=False, core_only=False):
    inputs = load_inputs(training, frozen)
    pairs, numeric, frames, runs, static, factory, archive, splits, settings, config = inputs
    audit = feature_audit(gate_inputs(static, archive.loc[:, list(BASE[:2])].to_numpy()))
    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output / "gating_availability.csv", index=False)
    print(audit[["feature", "observed", "missing"]].to_string(index=False), flush=True)
    if audit_only:
        return
    models = tuple(ENSEMBLES)[:4] if core_only else tuple(ENSEMBLES)
    with threadpool_limits(limits=1):
        exports, probabilities, verification = evaluate(pairs, static, factory, archive, splits, settings, config, models)
        exports.update(assessment(pairs, probabilities, models))
        exports.update(weight_diagnostics(exports["pair_weights"], exports["gating_inputs"]))
        if "E6" in models:
            exports.update(confidence_assessment(exports["confidence_calibration"], exports["hard_selection"]))
    exports["gating_availability"] = audit
    for name, frame in exports.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
        if name not in {"inner_oof_predictions", "prediction_transitions"}:
            frame.to_csv(output / f"{name}.csv", index=False)
    files = [frozen / name for name in ("model_manifest.json", "training_oof_predictions.parquet",
                                       "nested_tuning.parquet", "nested_inner_splits.parquet")]
    files += [training / "analysis" / name for name in ("run_features.parquet", "features_gemini_3.parquet", "features_gpt_1.parquet")]
    manifest = {"split": "train", "cohort": POLICY, "pairs": len(pairs), "discussions": pairs["post_id"].nunique(),
                "models": list(models), "tolerance": TOLERANCE, "verification": verification,
                "heldout_outcomes_read": False,
                "source_sha256": {path.name: input_fingerprint(path) for path in files},
                "export_sha256": {f"{name}.parquet": input_fingerprint(output / f"{name}.parquet") for name in exports}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if "E6" in models:
        plot_calibration(output, exports["calibration_curves"])
    write_report(output / "ensemble_report.md", exports, verification, models)
    export_visual_data(output, training, pairs, numeric, frames, runs, probabilities, exports["pair_weights"], models)
    print(f"Completed {', '.join(models)} on {len(pairs):,} outer-validation training observations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=FULL)
    parser.add_argument("--frozen", type=Path, default=HELDOUT / "models", help="Directory containing archived training CV files.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--core-only", action="store_true", help="Evaluate E0–E3 only.")
    args = parser.parse_args()
    run(args.training, args.frozen, args.output, args.audit_only, args.core_only)
