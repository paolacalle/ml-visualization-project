"""Verify the blinded freeze, then evaluate the fixed comparisons on published outcomes."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from prepare_heldout_extraction import HELDOUT, json_file
from evaluate_full_gemini import compare
from evaluate_predictive_pilot import REPLY_KEY, input_fingerprint
from freeze_heldout_models import BASELINES, COMPARISONS, MODELS, POLICIES, REFERENCES
from report_heldout_extraction import read, verify
from score_frozen_heldout import PAIR_FIELDS, frozen_probabilities, pair_index, published_labels

CONTRASTS = [*COMPARISONS, ("H11", "H10", "secondary_compact_vs_full")]
PRIMARY = ("gemini_complete", "all", "H10", "H2", "log_loss")
EXPECTED = dict(zip(POLICIES, (705, 767, 807), strict=True))


def annotation_inputs(run):
    numeric = pd.read_parquet(run / "prepared/reply_p6_no_labels.parquet").set_index(REPLY_KEY)
    frames = {
        name: pd.read_parquet(run / "annotations" / f"{name}_reply_features.parquet").set_index(REPLY_KEY)
        for name in ("gemini", "gpt")
    }
    return numeric, frames


def verify_unblinding(run, output):
    active = run / "models"
    blind = run / "scoring"
    annotation = read(run / "annotations/annotation_coverage.json")
    if not annotation["complete"] or annotation["outcomes_loaded"]:
        raise ValueError("The extraction export is incomplete or was not produced blind.")
    prior = verify(run, annotation)
    settings = read(active / "model_manifest.json")
    seal = read(blind / "scoring_manifest.json")
    p6 = run / "prepared/reply_p6_no_labels.parquet"
    p6_meta = read(p6.with_name("reply_p6_manifest.json"))
    if (settings["primary_comparison"] != list(PRIMARY[2:4]) or settings["primary_policy"] != PRIMARY[0]
            or settings["models"] != {model: list(terms) for model, terms in MODELS.items()}
            or seal["model_sha256"] != settings["model_sha256"] or p6_meta["labels_read"]
            or input_fingerprint(p6) != p6_meta["sha256"] or seal["p6_sha256"] != p6_meta["sha256"]
            or p6_meta["p6_replay_sha256"] != input_fingerprint(run / "p6_reproducibility.json")
            or not read(run / "p6_reproducibility.json")["passed"]):
        raise ValueError("The model, P6, and prediction manifests disagree.")

    pairs = pair_index(run, read(run / "extraction_preparation.json")).sort_index()
    canonical = ~pairs.duplicated(["post_id", "a_comment_id", "b_comment_id"])
    if len(pairs) != 807 or canonical.sum() != 802 or not pairs["a_comment_id"].lt(pairs["b_comment_id"]).all():
        raise ValueError("The frozen deduplication or A/B orientation changed.")
    cohorts = pairs[PAIR_FIELDS].assign(deduplicated=canonical)
    predictions = pd.read_parquet(blind / "predictions_no_labels.parquet")
    if list(predictions.columns) != [*PAIR_FIELDS, "policy", "model", "probability_a_wins", "baseline_fallback"]:
        raise ValueError("Unexpected columns in the label-free prediction seal.")
    keys = ["policy", "model", "pair_id"]
    predictions = predictions.set_index(keys).sort_index()
    if not predictions.index.is_unique or not predictions["probability_a_wins"].between(0, 1).all():
        raise ValueError("Predictions are duplicated, missing, or outside the probability range.")
    numeric, frames = annotation_inputs(run)
    artifact = joblib.load(active / "frozen_models.joblib")
    for specification in settings["settings"]:
        fitted = artifact["bundles"][specification["training_policy"]]["fitted"][specification["model"]]
        logistic = fitted.named_steps["logisticregression"]
        scaler = fitted.named_steps["standardscaler"]
        if (list(fitted.feature_names_in_) != specification["columns"] or logistic.C != specification["c"]
                or logistic.l1_ratio != float(specification["penalty"] == "l1")
                or logistic.fit_intercept or scaler.with_mean):
            raise ValueError("A fitted pipeline differs from its declared training configuration.")
    with threadpool_limits(limits=1):
        reconstructed, coverage, _ = frozen_probabilities(pairs, numeric, frames, artifact)
    rebuilt = reconstructed.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(predictions, rebuilt, atol=1e-12, rtol=0)
    if coverage != seal["coverage"] or set(predictions.index.get_level_values("policy")) != set(POLICIES):
        raise ValueError("Reconstructed policy coverage differs from the blind seal.")
    for policy, expected in EXPECTED.items():
        block = predictions.loc[policy]
        ids = block.loc["H2"].index
        if len(ids) != expected or set(block.index.get_level_values("model")) != set(MODELS):
            raise ValueError(f"Unexpected model population for {policy}.")
        if any(not block.loc[model].index.equals(ids) for model in MODELS):
            raise ValueError(f"Models in {policy} do not use identical observations.")
        if block.loc[list(BASELINES), "baseline_fallback"].any():
            raise ValueError("A baseline model unexpectedly fell back.")
        if policy == "full_baseline_fallback":
            for name, reference in REFERENCES.items():
                selected = block.loc[name]
                missing = selected.index[selected["baseline_fallback"]]
                np.testing.assert_array_equal(selected.loc[missing, "probability_a_wins"],
                                              block.loc[reference].loc[missing, "probability_a_wins"])
        cohorts[policy] = cohorts.index.isin(ids)
    error = (predictions["probability_a_wins"] - rebuilt["probability_a_wins"]).abs().max()
    cohorts.to_parquet(output / "evaluation_cohorts_no_labels.parquet", index=False)
    integrity = {
        **prior, "heldout_labels_read_during_verification": False, "model_configuration_sha256": input_fingerprint(
            active / "model_manifest.json"),
        "frozen_protocol_sha256": input_fingerprint(run / "frozen_evaluation_protocol.md"),
        "predictions_sha256": seal["predictions_sha256"], "model_sha256": seal["model_sha256"],
        "p6_sha256": seal["p6_sha256"], "verified_heldout_prediction_rows": len(predictions),
        "maximum_inference_replay_absolute_difference": float(error), "coverage": coverage,
        "contrast_family_declared_before_unblinding": CONTRASTS,
        "cohort_sha256": input_fingerprint(output / "evaluation_cohorts_no_labels.parquet"),
    }
    json_file(output / "integrity_before_unblinding.json", integrity)
    return pairs, cohorts, predictions.reset_index(), integrity


def cohort_metrics(pairs, cohorts, predictions):
    masks = {
        "all": pd.Series(True, index=pairs.index),
        "unique_unordered_pairs": cohorts["deduplicated"],
        **{regime: pairs["length_regime"].eq(regime) for regime in ("short_short", "long_long", "mixed")},
    }
    metrics, intervals, sample_sizes, fallback_sizes = [], [], [], []
    for policy in POLICIES:
        selected = predictions.loc[predictions["policy"].eq(policy)]
        wide = selected.pivot(index="pair_id", columns="model", values="probability_a_wins").loc[:, list(MODELS)]
        fallback = selected.pivot(index="pair_id", columns="model", values="baseline_fallback")
        for cohort, mask in masks.items():
            available = pairs.loc[mask & cohorts[policy]]
            same = wide.loc[available.index]
            if available["a_wins"].nunique() != 2 or not np.isfinite(same.to_numpy()).all():
                raise ValueError(f"{policy} {cohort} is not valid for the frozen paired metrics.")
            m, contrasts, _ = compare(available, same, CONTRASTS, cohort=cohort, method="independent_heldout",
                                      half_credit_ties=True)
            metrics.extend({**row, "policy": policy} for row in m)
            intervals.extend({**row, "policy": policy,
                              "analysis_role": "primary" if (policy, cohort, row["model"], row["reference"], row["metric"])
                              == PRIMARY else "exploratory_subgroup" if cohort in ("short_short", "long_long", "mixed")
                              else "secondary"}
                             for row in contrasts)
            sample_sizes.append({
                "policy": policy, "cohort": cohort, "pairs": len(available),
                "discussions": available["post_id"].nunique(), "reference_pairs": int(mask.sum()),
                "reference_discussions": pairs.loc[mask, "post_id"].nunique(),
                "pair_coverage": len(available) / mask.sum(),
            })
            for name, count in fallback.loc[available.index].sum().items():
                fallback_sizes.append({"policy": policy, "cohort": cohort, "model": name,
                                       "pairs": len(available), "baseline_fallback_pairs": int(count),
                                       "baseline_fallback_fraction": count / len(available)})
    return tuple(map(pd.DataFrame, (metrics, intervals, sample_sizes, fallback_sizes)))


def evaluate(run):
    output = run / "evaluation"
    output.mkdir(exist_ok=True)
    pairs, cohorts, predictions, integrity = verify_unblinding(run, output)
    print("Integrity passed. Unblinding the published outcomes against the sealed predictions.", flush=True)
    pairs["a_wins"] = published_labels(run, pairs)
    pairs["fold"] = pd.array([pd.NA] * len(pairs), dtype="Int64")
    outcomes = pairs[["pair_id", "post_id", "a_wins"]].reset_index(drop=True)
    outcomes.to_parquet(output / "actual_outcomes.parquet", index=False)
    with threadpool_limits(limits=1):
        held, differences, sizes, fallback = cohort_metrics(pairs, cohorts, predictions)
    train = pd.read_parquet(run / "models/training_cv_performance.parquet").rename(columns={"cohort": "policy"})
    training_match = held.loc[held["cohort"].eq("all")].merge(
        train.drop(columns=["method", "bootstrap_draws"]), on=["policy", "model", "metric"],
        suffixes=("_heldout", "_training_cv"), validate="one_to_one",
    )
    training_match["heldout_minus_training_cv"] = training_match["estimate_heldout"] - training_match["estimate_training_cv"]
    for name, frame in {
        "performance": held, "paired_intervals": differences, "cohort_sizes": sizes, "fallback_summary": fallback,
        "training_vs_heldout": training_match,
        "primary_comparison": differences.loc[differences["policy"].eq(PRIMARY[0]) & differences["cohort"].eq("all")
                                               & differences["model"].eq("H10") & differences["reference"].eq("H2")],
        "length_regimes": held.loc[held["cohort"].isin(("short_short","long_long","mixed"))],
        "deduplication_sensitivity": held.loc[held["cohort"].eq("unique_unordered_pairs")],
    }.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    json_file(output / "evaluation_manifest.json", {
        "primary": dict(zip(("policy", "cohort", "model", "reference", "metric"), PRIMARY, strict=True)),
        "heldout_prediction_sha256": integrity["predictions_sha256"],
        "integrity_sha256": input_fingerprint(output / "integrity_before_unblinding.json"),
        "outcomes_sha256": input_fingerprint(output / "actual_outcomes.parquet"),
        "outcomes_joined_after_integrity_verification": True,
        "tie_credit": 0.5, "bootstrap_draws_requested": 1000,
    })
    return held, differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        output = args.run / "evaluation"
        output.mkdir(exist_ok=True)
        verify_unblinding(args.run, output)
    else:
        evaluate(args.run)
