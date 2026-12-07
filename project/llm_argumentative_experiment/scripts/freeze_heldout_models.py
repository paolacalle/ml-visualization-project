"""Freeze H0–H11 using only archived training assignments and annotations."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from prepare_heldout_extraction import FULL, HELDOUT, json_file
from audit_argumentative_discovery import reply_linguistics
from config_loader import load_yaml
from evaluate_argument_length_regimes import CONFIG, WORD
from evaluate_argument_length_sensitivity import TIMING, pair_keys, spline
from evaluate_full_gemini import P6, compare, fit_classifier, load_training, nested_oof
from evaluate_predictive_pilot import REPLY_KEY, input_fingerprint, pair_differences
from explicit_feature_selection import annotate

# The names are shared with the future scoring path.
MODELS = {
    "H0": ("length",),
    "H1": ("controls",),
    "H2": ("p6",),
    "H3": ("all",),
    "H4": ("controls", "counts"),
    "H5": ("controls", "densities"),
    "H6": ("controls", "strategies"),
    "H7": ("controls", "quality"),
    "H8": ("controls", "strategies", "quality"),
    "H9": ("controls", "all"),
    "H10": ("p6", "all"),
    "H11": ("p6", "focused"),
}
BASELINES = ("H0", "H1", "H2")
REFERENCES = {
    "H3": "H1", "H4": "H1", "H5": "H1", "H6": "H1", "H7": "H1",
    "H8": "H1", "H9": "H1", "H10": "H2", "H11": "H2",
}
COMPARISONS = [
    (name, reference, "primary_explicit" if name == "H10" else "secondary")
    for name, reference in REFERENCES.items()
] + [("H5", "H4", "secondary_density_vs_raw"), ("H8", "H9", "secondary_excluding_counts")]
POLICIES = ("gemini_complete", "gemini_first", "full_baseline_fallback")


def feature_groups(definitions):
    counts = ["claim_count", "premise_count"]
    return {
        "counts": counts, "densities": [f"{name}_per_100_words" for name in counts],
        "strategies": [name for name, spec in definitions.items() if spec["type"] == "binary"],
        "quality": ["reasoning_development", "evidence_integration", "op_relevance"],
        "focused": ["evidence_integration", "reasoning_development"], "all": list(definitions),
    }


def annotation_design(pairs, replies, frames, groups, *, fallback):
    deltas = {}
    for model, frame in frames.items():
        observed = frame.reindex(replies.index)[groups["all"]]
        density = observed[groups["counts"]].div(replies[WORD], axis=0).mul(100)
        density.columns = groups["densities"]
        deltas[model] = pair_differences(pairs, observed.join(density)).rename(
            columns=lambda name: name.removeprefix("a_minus_b_"),
        )
    preferred = dict.fromkeys(deltas["gemini"], "gemini")
    return annotate(pairs, deltas, preferred, fallback=fallback)


def spline_domains(replies):
    return np.log1p(replies[[WORD]].to_numpy()), replies[[TIMING]].to_numpy()


def fit_transforms(pairs, replies, controls):
    return tuple(spline(values, controls) for values in spline_domains(replies.loc[pair_keys(pairs)]))


def designs(pairs, replies, argumentative, groups, p6_features, transforms, *, names=MODELS):
    values = replies.loc[pair_keys(pairs)]
    length, timing = (fit.transform(domain) for fit, domain in zip(transforms, spline_domains(values), strict=True))
    nonlinear = {}
    for prefix, array in (("length", length), ("timing", timing)):
        nonlinear.update({f"{prefix}_spline_{i}": array[:, i] for i in range(array.shape[1])})
    values = values.assign(**nonlinear)
    linear = pair_differences(pairs, values)
    # The original P6 archive subtracts float32 cosine scores before widening them.
    cosine_name = "a_minus_b_op_cosine"
    linear[cosine_name] = pair_differences(pairs, values[["op_cosine"]].astype("float32"))[cosine_name]
    linear = linear.rename(columns=lambda col: col.removeprefix("a_minus_b_"))
    length_terms = [WORD, *(name for name in nonlinear if name.startswith("length_"))]
    timing_terms = [TIMING, *(name for name in nonlinear if name.startswith("timing_"))]
    all_groups = {
        **groups, "length": length_terms, "controls": [*length_terms, *timing_terms],
        "p6": [*p6_features, *nonlinear],
    }
    data = linear.join(argumentative)
    return {name: data[[term for group in MODELS[name] for term in all_groups[group]]] for name in names}


def train_group(tag, pairs, replies, argumentative, groups, p6, controls, config, names, *, score_all=None):
    partition_cache = {}
    extended = {}

    def build(fit, score, outer, inner):
        if inner is None and score_all is not None:
            score = score_all.loc[score_all["fold"].eq(outer)]
        if not pair_keys(fit).intersection(pair_keys(score)).empty:
            raise ValueError("A reply occurs on both sides of a fitting partition.")
        rows = pd.concat([fit, score])
        result = designs(rows, replies, argumentative, groups, p6, fit_transforms(fit, replies, controls), names=names)
        if inner is None:
            partition_cache[outer] = result
        return result

    def capture(name, outer, fitted, design):
        rows = score_all.loc[score_all["fold"].eq(outer)]
        design = design.loc[rows.index].dropna()
        if not design.empty:
            extended.setdefault(name, []).append(pd.Series(fitted.predict_proba(design)[:, 1], index=design.index))

    oof, validation, tuning, splits = nested_oof(
        pairs, dict.fromkeys(names), config, tag, partition_designs=build,
        on_outer_fit=capture if score_all is not None else None,
    )
    transforms = fit_transforms(pairs, replies, controls)
    final_designs = designs(pairs, replies, argumentative, groups, p6, transforms, names=names)
    grid = list(product(config["penalties"], config["c_values"]))
    grid_rows, fittings, settings = [], {}, []
    for name in names:
        losses = {}
        for penalty, c in grid:
            fold_losses = []
            for fold, design in partition_cache.items():
                fit = pairs.loc[pairs["fold"].ne(fold)]
                validation_fold = pairs.loc[pairs["fold"].eq(fold)]
                model = fit_classifier(design[name], fit, config, penalty, c)
                p = model.predict_proba(design[name].loc[validation_fold.index])[:, 1]
                loss = log_loss(validation_fold["a_wins"], p, labels=[0, 1])
                fold_losses.append(loss)
                grid_rows.append({"training_policy": tag, "model": name, "fold": fold,
                                  "penalty": penalty, "c": c, "log_loss": loss})
            losses[penalty, c] = float(np.mean(fold_losses))
        penalty, c = min(grid, key=losses.__getitem__)
        fitted = fit_classifier(final_designs[name], pairs, config, penalty, c)
        fittings[name] = fitted
        settings.append({
            "training_policy": tag, "model": name, "pairs": len(pairs), "discussions": pairs["post_id"].nunique(),
            "penalty": penalty, "c": c, "mean_grouped_cv_log_loss": losses[penalty, c],
            "columns": final_designs[name].columns.to_list(),
        })
    scored = pd.DataFrame({name: pd.concat(parts) for name, parts in extended.items()})
    return ({"splines": transforms, "fitted": fittings}, oof, scored, settings,
            {"final_training_grid": pd.DataFrame(grid_rows), "nested_tuning": tuning,
             "nested_inner_validation": validation, "nested_inner_splits": splits})


def training_outputs(rows, frames, cohort):
    return compare(rows, frames, COMPARISONS, cohort=cohort, method="training_nested_cv", half_credit_ties=True)


def freeze(training, baseline, output):
    plan = load_yaml(CONFIG)
    config = load_yaml(CONFIG.parent / plan["model_selection_config"])
    controls = load_yaml(CONFIG.parent / plan["flexible_controls_config"])
    config = {**config, "solver": controls["solver"], "symmetric_pairs": True}
    pairs, archive, _, _ = load_training(training, baseline, config)
    replies, sources = reply_linguistics(pairs, archive, baseline)
    p6 = [name.removeprefix("a_minus_b_") for name in json.loads((baseline / "results.json").read_text())["features"]]
    protocol = training / "protocol/config/features.yaml"
    groups = feature_groups(load_yaml(protocol)["features"])
    paths = {model: training / "analysis" / f"features_{key}.parquet"
             for model, key in (("gemini", "gemini_3"), ("gpt", "gpt_1"))}
    frames = {model: pd.read_parquet(path).set_index(REPLY_KEY) for model, path in paths.items()}
    gemini, _ = annotation_design(pairs, replies, frames, groups, fallback=False)
    hybrid, _ = annotation_design(pairs, replies, frames, groups, fallback=True)
    strict = pairs.loc[gemini[groups["all"]].notna().all(axis=1)]
    joint = pairs.loc[hybrid[groups["all"]].notna().all(axis=1)]
    if (len(pairs), len(strict), len(joint)) != (3451, 3053, 3299):
        raise ValueError("The frozen training cohort sizes differ from the archived analyses.")
    designs_full = {"gemini_complete": (strict, gemini, list(MODELS)),
                    "gemini_first": (joint, hybrid, list(MODELS)),
                    "full_baseline_fallback": (pairs, hybrid, BASELINES)}
    output.mkdir(parents=True, exist_ok=True)
    bundles, predictions, settings, diagnostics = {}, {}, [], {}
    metric_rows, delta_rows, pred_rows = [], [], []
    with threadpool_limits(limits=1):
        for tag, (rows, argumentative, names) in designs_full.items():
            artifact, oof, extended, selected, tables = train_group(
                tag, rows, replies, argumentative, groups, p6, controls, config, names,
                score_all=pairs if tag == "gemini_first" else None,
            )
            bundles[tag], predictions[tag] = artifact, oof
            settings.extend(selected)
            for name, table in tables.items():
                diagnostics.setdefault(name, []).append(table)
            if tag in POLICIES[:2]:
                performance, deltas, scored = training_outputs(rows, oof, tag)
                metric_rows.extend(performance)
                delta_rows.extend(deltas)
                pred_rows.append(scored.assign(baseline_fallback=False))
            if tag == "gemini_first":
                full_hybrid = extended
            print(f"Froze {len(names)} models on {len(rows):,} training pairs for {tag}.", flush=True)

        full = predictions["full_baseline_fallback"].copy()
        fallback_flags = {}
        for name, reference in REFERENCES.items():
            augmentation = full_hybrid[name].reindex(pairs.index)
            fallback_flags[name] = augmentation.isna()
            full[name] = augmentation.fillna(full[reference])
        performance, deltas, scored = training_outputs(pairs, full, "full_baseline_fallback")
        metric_rows.extend(performance)
        delta_rows.extend(deltas)
        flags = pd.DataFrame(fallback_flags).rename_axis("pair_id").reset_index().melt(
            id_vars="pair_id", var_name="model", value_name="baseline_fallback",
        )
        pred_rows.append(scored.merge(flags, on=["pair_id", "model"], how="left", validate="one_to_one").assign(
            baseline_fallback=lambda frame: frame["baseline_fallback"].eq(True),
        ))

    path = output / "frozen_models.joblib"
    joblib.dump({"bundles": bundles, "p6_features": p6, "feature_groups": groups}, path, compress=3)
    for name, frames in diagnostics.items():
        pd.concat(frames, ignore_index=True).to_parquet(output / f"{name}.parquet", index=False)
    pd.DataFrame(metric_rows).to_parquet(output / "training_cv_performance.parquet", index=False)
    pd.DataFrame(delta_rows).to_parquet(output / "training_cv_paired_intervals.parquet", index=False)
    pd.concat(pred_rows, ignore_index=True).to_parquet(output / "training_oof_predictions.parquet", index=False)
    json_file(output / "model_manifest.json", {
        "dataset_split": "train", "models": MODELS, "settings": settings, "model_selection": config,
        "training_cohorts": {tag: len(rows) for tag, (rows, _, _) in designs_full.items()},
        "p6_features": p6, "feature_groups": groups, "primary_comparison": ["H10", "H2"],
        "primary_policy": "gemini_complete", "model_sha256": input_fingerprint(path), "sklearn_version": sklearn_version,
        "input_sha256": {str(path): input_fingerprint(path) for path in
                         [*sources, *paths.values(), protocol, training / "prepared/pair_manifest.parquet",
                          baseline / "results.json", baseline / "oof_predictions.parquet", CONFIG,
                          CONFIG.parent / plan["model_selection_config"], CONFIG.parent / plan["flexible_controls_config"]]},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--output", type=Path, default=HELDOUT / "models")
    args = parser.parse_args()
    freeze(args.training, args.baseline, args.output)
