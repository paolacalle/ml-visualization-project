"""Reproduce the frozen training models, then refit prespecified feature removals."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_argumentative_discovery import reply_linguistics
from config_loader import load_yaml
from evaluate_argument_length_sensitivity import WORD, TIMING, pair_keys
from evaluate_full_gemini import P6, load_training, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, input_fingerprint, pair_differences
from explicit_feature_selection import FOCUS, flexible_controls
from prepare_full_training import EXPERIMENT, FULL

CONFIG = EXPERIMENT / "config/predictive_combined_importance.yaml"
OUTPUT_NAME = "combined_feature_importance"
REFERENCES = {
    "controls": "controls__baseline__none_0", "p6": "p6__baseline__none_0",
    "controls_raw": "controls__gemini__all_25", "p6_raw": "p6__gemini__all_25",
}
MODELS = {
    "controls": ("controls", None), "p6": ("p6", None), "controls_raw": ("controls", "raw"),
    "p6_raw": ("p6", "raw"), "controls_density": ("controls", "density"), "p6_density": ("p6", "density"),
}
MODEL_LABELS = {
    "controls": "Controls", "p6": "P6", "controls_raw": "Controls + raw", "p6_raw": "P6 + raw",
    "controls_density": "Controls + density", "p6_density": "P6 + density",
}
REGIMES = {
    "unrestricted": "All pairs", "short_short": "Short–Short", "long_long": "Long–Long", "mixed": "Mixed",
}
P6_AUDIT = {
    WORD: ("raw_count", "Reply length control kept on its original scale with its spline"),
    TIMING: ("continuous_score", "Logged reply-delay control with its spline"),
    "mean_content_word_zipf": ("continuous_score", "Mean content-word Zipf frequency"),
    "has_external_link": ("binary_detection", "Presence of an external link"),
    "net_sentiment": ("continuous_score", "Positive minus negative sentiment probability"),
    "op_cosine": ("continuous_score", "Cosine similarity of OP and reply"),
    **dict.fromkeys(("strategy::Direct start", "strategy::1st person pl.", "strategy::Factuality",
                    "strategy::Direct question"), ("binary_detection", "Binary ConvoKit strategy detection")),
}
NICE = {WORD: "Word count", TIMING: "Reply timing", "focus_joint": "Evidence + reasoning",
        "linguistic_features": "Additional P6 linguistic features", "argumentative_all": "All argumentative features",
        "family_controls": "Controls (length + timing)", "op_cosine": "OP cosine",
        "mean_content_word_zipf": "Mean content-word Zipf", "op_relevance": "OP relevance",
        "op_claim_reference": "OP claim reference", "has_external_link": "External link"}


def label(feature):
    return NICE.get(feature, feature.removeprefix("family_").replace("strategy::", "").replace("_", " ").capitalize())


def load_inputs(run, config_path):
    recipe = load_yaml(config_path)
    ref_path = config_path.parent / recipe["reference_protocol"]
    reference = load_yaml(ref_path)
    grid_path = config_path.parent / reference["model_selection_config"]
    controls_path = config_path.parent / reference["flexible_controls_config"]
    grid, controls = load_yaml(grid_path), load_yaml(controls_path)
    grid = {**grid, "solver": controls["solver"], "symmetric_pairs": True}
    if recipe["dataset_split"] != "train" or recipe["short_word_threshold"] != 100:
        raise ValueError("Expected the existing training-only length regime protocol.")
    assignments, archive, base, complete = load_training(run, P6, grid)
    replies, sources = reply_linguistics(assignments, archive, P6)
    pairs = assignments.loc[complete].copy()
    if len(pairs) != recipe["expected_pairs"]:
        raise ValueError("The fixed 3,053-pair archive changed.")
    keys = pair_keys(pairs)
    replies = replies.loc[keys]
    gemini_path = run / "analysis/features_gemini_3.parquet"
    features_path = run / "protocol/config/features.yaml"
    gemini = pd.read_parquet(gemini_path).set_index(REPLY_KEY)
    definitions = load_yaml(features_path)["features"]
    archived_regimes = run / "predictive/argument_length_regimes/cohort_assignments.parquet"
    regime_frame = pd.read_parquet(archived_regimes).set_index("pair_id", drop=False).loc[pairs.index]
    pd.testing.assert_frame_equal(pairs[IDENTIFIERS], regime_frame[IDENTIFIERS])
    for side in ("a", "b"):
        reply_keys = pd.MultiIndex.from_arrays([pairs["post_id"], pairs[f"{side}_comment_id"]])
        np.testing.assert_array_equal(replies.loc[reply_keys, WORD], regime_frame[f"{side}_word_count"])
    pairs["length_regime"] = regime_frame["length_regime"]
    short = regime_frame[["a_word_count","b_word_count"]].lt(recipe["short_word_threshold"])
    np.testing.assert_array_equal(pairs.length_regime, np.select(
        [short.all(axis=1), ~short.any(axis=1)], ["short_short", "long_long"], default="mixed",
    ))
    if set(replies.columns) != set(P6_AUDIT) or len(definitions) != 25:
        raise ValueError("Original predictor definitions changed.")
    family = {WORD: "family_controls", TIMING: "family_controls"}
    family.update({name: "linguistic_features" for name in replies if name not in family})
    category = {"count": "argumentative_counts", "binary": "argumentative_strategies", "ordinal": "argumentative_quality"}
    family.update({name: category[definition["type"]] for name, definition in definitions.items()})
    required_counts = [name for name in definitions if family[name] == "argumentative_counts"]
    if set(required_counts) != {"claim_count", "premise_count"}:
        raise ValueError("The normalization audit requires exactly the two archived argumentative counts.")
    audit = []
    for name, (kind, desc) in P6_AUDIT.items():
        audit.append({"feature": name, "family": family[name], "type": kind, "source": "P6",
                      "eligible_for_density": False, "decision": desc})
    for name, definition in definitions.items():
        kind = {"binary": "binary_detection", "count": "raw_count", "ordinal": "ordinal_rating"}[definition["type"]]
        audit.append({
            "feature": name, "family": family[name], "type": kind, "source": "Gemini",
            "eligible_for_density": kind == "raw_count",
            "decision": {"raw_count": "Replace with count per 100 words in density models",
                         "binary_detection": "Average of binary detections across valid scheduled runs",
                         "ordinal_rating": "Average of ordinal ratings across valid scheduled runs"}[kind],
        })
    words = replies[WORD]
    zero_word = words.le(0)
    if zero_word.any() or words.isna().any():
        raise ValueError("Density is undefined without a positive denominator. The fixed cohort cannot be changed.")
    raw = gemini.loc[keys, list(definitions)]
    density_counts = raw[required_counts].div(words, axis=0).mul(100).add_suffix("_per_100_words")
    density = raw.drop(columns=required_counts).join(density_counts)
    order = [f"{name}_per_100_words" if name in required_counts else name for name in raw.columns]
    density = density[order]
    families = {group: [name for name, category_name in family.items() if category_name == group]
                for group in dict.fromkeys(family.values())}
    targets = {name: [name] for name in family}
    targets.update(families)
    targets["argumentative_all"] = list(definitions)
    targets["focus_joint"] = list(FOCUS)
    sources = [*sources, P6 / "results.json", P6 / "oof_predictions.parquet", gemini_path, features_path,
               archived_regimes, grid_path, controls_path, ref_path, config_path,
               run / "prepared/pair_manifest.parquet", run / "analysis/coverage_report.json"]
    return pairs, replies, {key: base[key] for key in ("controls", "p6")}, raw, density, pd.DataFrame(audit), targets, controls, grid, recipe, sources


def original_name(term):
    if term.startswith("a_minus_b_log_length_spline_"):
        return WORD
    if term.startswith("a_minus_b_log_timing_spline_"):
        return TIMING
    return term.removeprefix("argumentative__").removeprefix("a_minus_b_").removesuffix("_per_100_words")


def evaluation_design(pairs, replies, bases, raw, density, controls):
    pair_values = {
        name: pair_differences(pairs, data).rename(columns=lambda term: term.removeprefix("a_minus_b_")).add_prefix(
            "argumentative__")
        for name, data in (("raw", raw), ("density", density))
    }

    def build(fit, score, outer, inner):
        baseline = flexible_controls(fit, score, bases, replies, controls)
        return {name: baseline[family] if variant is None else baseline[family].join(
                    pair_values[variant].loc[baseline[family].index])
                for name, (family, variant) in MODELS.items()}
    return build


def verify_archive(pairs, frame, choices, run):
    path = run / "predictive/final_explicit/oof_predictions.parquet"
    archive = pd.read_parquet(path)
    archive = archive.loc[archive["cohort"].eq("gemini_native")]
    archived_choices = pd.read_parquet(run / "predictive/final_explicit/choices.parquet")
    archived_choices = archived_choices.loc[archived_choices["cohort"].eq("gemini_native")]
    errors = {}
    for name, prior in REFERENCES.items():
        rows = archive.loc[archive["model"].eq(prior)].set_index("pair_id", drop=False)
        if not rows.index.is_unique or set(rows.index) != set(pairs.index):
            raise ValueError("The reference archive has different pair coverage.")
        rows = rows.loc[pairs.index]
        pd.testing.assert_frame_equal(rows[IDENTIFIERS], pairs[IDENTIFIERS])
        np.testing.assert_allclose(frame[name], rows["oof_probability_a_wins"], atol=1e-12, rtol=0)
        columns = ["outer_fold", "penalty", "c", "mean_inner_validation_log_loss"]
        pd.testing.assert_frame_equal(
            choices.loc[choices.model.eq(name), columns].reset_index(drop=True),
            archived_choices.loc[archived_choices.model.eq(prior), columns].reset_index(drop=True),
            atol=1e-12, rtol=0,
        )
        errors[name] = float(frame[name].sub(rows["oof_probability_a_wins"]).abs().max())
    return path, errors


def drop_plan(fold_models, targets):
    # Exact duplicate column sets share their refit, including ablations equal to another reference.
    template = {name: tuple(fold_models[1, name]["design"].columns) for name in MODELS}
    known = {terms: name for name, terms in template.items()}
    settings, active = [], {}
    for name, columns in template.items():
        original = {original_name(column) for column in columns}
        for target, features in targets.items():
            overlap = original.intersection(features)
            if not overlap:
                continue
            retained = tuple(column for column in columns if original_name(column) not in overlap)
            key = known.get(retained)
            if key is None:
                key = f"drop_{len(active) + 1:03}" if retained else "intercept_free_empty"
                known[retained] = key
                if retained:
                    active[key] = (name, retained)
            settings.append({"model": name, "target": target, "prediction_column": key,
                             "removed_features": sorted(overlap), "remaining_columns": len(retained)})
    return pd.DataFrame(settings), active


def correlations(pairs, replies, raw, density):
    records = []
    for regime in REGIMES:
        rows = pairs if regime == "unrestricted" else pairs.loc[pairs["length_regime"].eq(regime)]
        keys = pair_keys(rows)
        for representation, argumentative in (("raw", raw), ("density", density)):
            sides = replies.loc[keys].join(argumentative.loc[keys], validate="one_to_one")
            sides.columns = [original_name(name) for name in sides.columns]
            signed = pair_differences(rows, sides).rename(columns=original_name)
            for level, data in (("reply", sides), ("signed_pair", signed)):
                for method in ("pearson", "spearman"):
                    values = data.corr(method=method).stack(future_stack=True).rename("correlation").reset_index()
                    values.columns = ["feature", "other_feature", "correlation"]
                    records.append(values.assign(regime=regime, representation=representation, level=level,
                                                 statistic=method, observations=len(data),
                                                 discussions=rows["post_id"].nunique()))
    return pd.concat(records, ignore_index=True)


def fit(run, config_path, output, *, reference_only=False):
    pairs, replies, base, raw, density, audit, targets, controls, grid, recipe, sources = load_inputs(run, config_path)
    output.mkdir(parents=True, exist_ok=True)
    builder = evaluation_design(pairs, replies, base, raw, density, controls)
    outer_models = {}

    def capture(name, outer, fitted, data):
        validation = pairs.loc[pairs["fold"].eq(outer)]
        outer_models[outer, name] = {"pipeline": fitted, "design": data.loc[validation.index]}

    with threadpool_limits(limits=1):
        baseline, inner, choices, splits = nested_oof(
            pairs, dict.fromkeys(MODELS), grid, "combined_importance", partition_designs=builder, on_outer_fit=capture,
        )
        path, errors = verify_archive(pairs, baseline, choices, run)
        print(f"Reproduced all four archived training references on {len(pairs):,} pairs. Maximum errors {errors}.",
              flush=True)
        tables = {"pair_assignments": pairs.reset_index(drop=True), "reference_oof": baseline.reset_index(),
                  "reference_inner_scores": inner, "reference_hyperparameters": choices, "grouped_inner_splits": splits,
                  "feature_definition_audit": audit, "feature_correlations": correlations(pairs, replies, raw, density)}
        for name, table in tables.items():
            table.to_parquet(output / f"{name}.parquet", index=False)
        model_path = output / "reference_outer_fits.joblib"
        joblib.dump(outer_models, model_path, compress=3)
        metadata = {
            "recipe": recipe, "selected_grid": grid, "original_features": len(audit),
            "zero_word_replies": 0, "normalized_p6_features": [], "normalized_argumentative_features": [
                "claim_count", "premise_count"],
            "reference_probability_max_absolute_error": errors, "outer_fit_sha256": input_fingerprint(model_path),
            "targets": targets, "input_sha256": {str(file): input_fingerprint(file) for file in [*sources, path]},
        }
        (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if reference_only:
            return
        plan, active = drop_plan(outer_models, targets)

        def build_drop(train, score, outer, fold):
            full = builder(train, score, outer, fold)
            return {key: full[source][list(retained)] for key, (source, retained) in active.items()}

        print(f"Refitting {len(active)} distinct ablations for {len(plan)} contrasts.", flush=True)
        removed, inner_drop, choices_drop, drop_splits = nested_oof(
            pairs, dict.fromkeys(active), grid, "combined_importance", partition_designs=build_drop,
        )
        pd.testing.assert_frame_equal(splits, drop_splits)
        if "intercept_free_empty" in set(plan["prediction_column"]):
            removed["intercept_free_empty"] = .5
        print("All grouped ablation refits finished.", flush=True)
    for name, table in {"ablation_plan": plan, "ablation_oof": removed.reset_index(),
                        "ablation_inner_scores": inner_drop, "ablation_hyperparameters": choices_drop}.items():
        table.to_parquet(output / f"{name}.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    fit(args.run, args.config, args.output or args.run / "predictive" / OUTPUT_NAME, reference_only=args.reference_only)
