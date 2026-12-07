"""Compare argumentative feature families within archived training length regimes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_argumentative_discovery import correlations, training_recipe
from config_loader import load_yaml
from dataset_loader import DEFAULT_PAIRS
from evaluate_argument_length_sensitivity import pair_keys, spline
from evaluate_full_gemini import compare, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, input_fingerprint, pair_differences
from prepare_full_training import EXPERIMENT, FULL
from prepare_predictive_pilot import match_training_assignments

CONFIG = EXPERIMENT / "config/predictive_argument_length_regimes.yaml"
WORD, DELAY = "word_count", "reply_delay_minutes"
COHORTS = ("unrestricted", "short_short", "long_long", "mixed")
LABELS = {
    "unrestricted": "Unrestricted", "short_short": "Short–Short", "long_long": "Long–Long", "mixed": "Mixed",
}
MODELS = {
    "M0": ("Word count", ("length",)),
    "M1": ("Flexible controls", ("length", "timing")),
    "M2": ("Counts", ("counts",)),
    "M3": ("Strategies", ("strategies",)),
    "M4": ("Quality", ("quality",)),
    "M5": ("Controls + counts", ("length", "timing", "counts")),
    "M6": ("Controls + strategies", ("length", "timing", "strategies")),
    "M7": ("Controls + quality", ("length", "timing", "quality")),
    "M8": ("Controls + strategies + quality", ("length", "timing", "strategies", "quality")),
    "M9": ("Controls + all argumentative features", ("length", "timing", "counts", "strategies", "quality")),
}
CONTRASTS = [
    ("M2", "M0", "counts_vs_word_count"),
    ("M3", "M2", "strategies_vs_counts"),
    ("M4", "M2", "quality_vs_counts"),
    ("M8", "M9", "excluding_counts_vs_all"),
    *((name, "M1", f"{name}_vs_controls") for name in ("M5", "M6", "M7", "M8", "M9")),
]


def inputs(run, plan, model):
    timing_folder = DEFAULT_PAIRS.parent / "reply-timing" / plan["timing_run"]
    training_recipe(timing_folder)
    sources = {
        "assignments": DEFAULT_PAIRS, "manifest": run / "prepared/pair_manifest.parquet",
        "timing": timing_folder / "paired_scores.parquet", "timing_metadata": timing_folder / "results.json",
        "gemini": run / "analysis" / f"features_{plan['gemini_representation']}.parquet",
        "features": run / "protocol/config/features.yaml", "coverage": run / "analysis/coverage_report.json",
    }
    coverage = json.loads(sources["coverage"].read_text())
    if not coverage["complete"] or plan["dataset_split"] != "train" or plan["gemini_representation"] != "gemini_3":
        raise ValueError("Use the complete training-only three-run Gemini archive.")
    sides = ("a", "b")
    train = pd.read_parquet(sources["assignments"], columns=[*IDENTIFIERS, *(f"{side}_{WORD}" for side in sides)])
    assignments = match_training_assignments(pd.read_parquet(sources["manifest"]), train).set_index("pair_id", drop=False)
    if len(assignments) != model["expected_training_pairs"] or set(assignments["fold"]) != {1, 2, 3}:
        raise ValueError("The expected full training pair assignments are unavailable.")
    timing = pd.read_parquet(sources["timing"], columns=[*IDENTIFIERS, *(f"{side}_{DELAY}" for side in sides)])
    timing = timing.set_index("pair_id", drop=False).loc[assignments.index]
    pd.testing.assert_frame_equal(timing[IDENTIFIERS], assignments[IDENTIFIERS])
    lengths = train.set_index("pair_id").loc[assignments.index]
    replies = pd.concat([
        pd.DataFrame({
            REPLY_KEY[0]: assignments["post_id"], REPLY_KEY[1]: assignments[f"{side}_comment_id"],
            WORD: lengths[f"{side}_{WORD}"], DELAY: timing[f"{side}_{DELAY}"],
        }) for side in sides
    ], ignore_index=True)
    if (replies.groupby(REPLY_KEY)[[WORD, DELAY]].nunique(dropna=False).gt(1).any().any()
            or not np.isfinite(replies[[WORD, DELAY]].to_numpy()).all()
            or replies[WORD].le(0).any() or replies[DELAY].lt(0).any()):
        raise ValueError("The reply-level training measurements are inconsistent or out of range.")
    replies = replies.drop_duplicates(REPLY_KEY).set_index(REPLY_KEY)

    features = load_yaml(sources["features"])["features"]
    groups = {
        "counts": ["claim_count", "premise_count"],
        "strategies": [name for name, definition in features.items() if definition["type"] == "binary"],
        "quality": ["reasoning_development", "evidence_integration", "op_relevance"],
    }
    ordered = [value for values in groups.values() for value in values]
    if len(groups["strategies"]) != 20 or set(ordered) != set(features):
        raise ValueError("The frozen 25 features do not match the three specified families.")
    gemini = pd.read_parquet(sources["gemini"]).set_index(REPLY_KEY)[ordered]
    deltas = pair_differences(assignments, gemini)
    complete = deltas.notna().all(axis=1)
    if (complete.sum() != model["expected_gemini_complete_pairs"]
            or complete.sum() != coverage["coverage"]["gemini_3"]["pairs_with_complete_vectors"]):
        raise ValueError("The archived 3,053-pair Gemini cohort changed.")
    assignments = assignments.loc[complete].copy()
    keys = pair_keys(assignments)
    replies = replies.loc[keys].join(gemini.loc[keys], validate="one_to_one")
    if not np.isfinite(replies.to_numpy()).all():
        raise ValueError("Eligible pairs must have all finite reply measurements.")
    for side in sides:
        keys = pd.MultiIndex.from_arrays([assignments["post_id"], assignments[f"{side}_comment_id"]])
        assignments[f"{side}_{WORD}"] = replies[WORD].loc[keys].to_numpy()
    short = assignments[[f"{side}_{WORD}" for side in sides]].lt(plan["short_word_threshold"])
    assignments["length_regime"] = np.select([short.all(axis=1), ~short.any(axis=1)], ["short_short", "long_long"],
                                               default="mixed")
    cohorts = {"unrestricted": assignments, **{
        name: assignments.loc[assignments["length_regime"].eq(name)] for name in COHORTS[1:]
    }}
    return cohorts, replies, groups, sources


def audit(cohorts, replies, groups):
    feature_family = {feature: family for family, names in groups.items() for feature in names}
    argumentative = list(feature_family)
    feature_family.update({WORD: "length", DELAY: "timing"})
    sizes, distributions, correlations_by_regime = [], [], []
    for cohort, pairs in cohorts.items():
        values = replies.loc[pair_keys(pairs)]
        sizes.append({
            "cohort": cohort, "pairs": len(pairs), "discussions": pairs["post_id"].nunique(),
            "unique_replies": len(values), "a_wins": int(pairs["a_wins"].sum()),
            **{f"fold_{fold}_pairs": int(pairs["fold"].eq(fold).sum()) for fold in (1, 2, 3)},
            **{f"fold_{fold}_discussions": pairs.loc[pairs["fold"].eq(fold), "post_id"].nunique()
               for fold in (1, 2, 3)},
        })
        signed = pair_differences(pairs, values).rename(columns=lambda name: name.removeprefix("a_minus_b_"))
        for level, observed in (("reply", values), ("signed_pair", signed)):
            table = observed.describe(percentiles=[.05, .25, .5, .75, .95]).T.rename_axis("feature").reset_index()
            table["zero_fraction"] = observed.eq(0).mean().reindex(table["feature"]).to_numpy()
            distributions.append(table.assign(cohort=cohort, level=level, family=table["feature"].map(feature_family)))
            corr = correlations(observed[argumentative], observed[[WORD]], "gemini_3", level)
            correlations_by_regime.append(corr.assign(cohort=cohort, family=corr["feature"].map(feature_family)))
    return {
        "cohort_sizes": pd.DataFrame(sizes), "feature_distributions": pd.concat(distributions, ignore_index=True),
        "word_count_correlations": pd.concat(correlations_by_regime, ignore_index=True),
        "cohort_assignments": cohorts["unrestricted"].reset_index(drop=True),
    }


def design_builder(replies, groups, controls, cohort, audit_rows, *, models=MODELS):
    def build(train, score, outer, inner):
        fit_keys, score_keys = pair_keys(train), pair_keys(score)
        if not fit_keys.intersection(score_keys).empty:
            raise ValueError("A reply crossed a fitting and scoring partition.")
        keys = fit_keys.append(score_keys)
        values = replies.loc[keys]
        raw = values.assign(**{DELAY: np.log1p(values[DELAY])})
        domains = {WORD: np.log1p(raw[[WORD]].to_numpy()), DELAY: raw[[DELAY]].to_numpy()}
        blocks = {}
        for family, feature in (("length", WORD), ("timing", DELAY)):
            basis = spline(domains[feature][:len(fit_keys)], controls).transform(domains[feature])
            columns = [f"{family}_spline_{i}" for i in range(basis.shape[1])]
            blocks[family] = [feature, *columns]
            raw[columns] = basis
        signed = pair_differences(pd.concat([train, score]), raw)
        audit_rows.append({
            "training_regime": cohort, "outer_fold": outer, "inner_fold": inner,
            "training_pairs": len(train), "scoring_pairs": len(score), "training_replies": len(fit_keys),
            "scoring_replies": len(score_keys), "overlapping_replies": 0,
        })
        fields = {**groups, **blocks}
        return {name: signed[[f"a_minus_b_{feature}" for family in families for feature in fields[family]]]
                for name, (_, families) in models.items()}
    return build


def fit_models(cohorts, replies, groups, controls, model):
    scores, fit_rows, coefficient_rows, inner_rows, choices, split_rows = {}, [], [], [], [], []
    for cohort, pairs in cohorts.items():
        if not pairs.groupby("fold")["a_wins"].nunique().reindex([1, 2, 3], fill_value=0).eq(2).all():
            raise ValueError(f"Every outer fold in {cohort} must represent both outcomes.")

        def capture(name, outer, fitted, design):
            beta = fitted.named_steps["logisticregression"].coef_[0]
            scale = fitted.named_steps["standardscaler"].scale_
            for term, value, divisor in zip(design.columns, beta, scale, strict=True):
                coefficient_rows.append({
                    "training_regime": cohort, "model": name, "outer_fold": outer,
                    "term": term.removeprefix("a_minus_b_"), "standardized_coefficient": value,
                    "training_scale": divisor,
                })

        oof, inner, tuning, splits = nested_oof(
            pairs, dict.fromkeys(MODELS), model, cohort,
            partition_designs=design_builder(replies, groups, controls, cohort, fit_rows), on_outer_fit=capture,
        )
        scores[cohort] = oof
        inner_rows.append(inner)
        choices.append(tuning)
        split_rows.append(splits)
        print(f"Fitted {len(MODELS)} models on {len(pairs):,} {LABELS[cohort]} pairs.", flush=True)
    return scores, {
        "fit_partitions": pd.DataFrame(fit_rows), "fold_coefficients": pd.DataFrame(coefficient_rows),
        "inner_validation": pd.concat(inner_rows, ignore_index=True),
        "selected_hyperparameters": pd.concat(choices, ignore_index=True),
        "inner_split_assignments": pd.concat(split_rows, ignore_index=True),
    }


def score_models(cohorts, scores):
    summaries, contrasts, predictions = [], [], []
    for cohort, pairs in cohorts.items():
        regimes = [cohort] if cohort == "unrestricted" else [cohort, "unrestricted"]
        wide = pd.concat([scores[regime].loc[pairs.index].add_prefix(f"{regime}__") for regime in regimes], axis=1)
        comparisons = [
            (f"{regime}__{model}", f"{regime}__{ref}", contrast)
            for regime in regimes for model, ref, contrast in CONTRASTS
        ]
        if cohort != "unrestricted":
            comparisons.extend((f"{cohort}__{name}", f"unrestricted__{name}", "subgroup_vs_unrestricted_training")
                               for name in MODELS)
        metrics, intervals, oof = compare(
            pairs, wide, comparisons, cohort=cohort, method="nested_tuned", half_credit_ties=True,
        )
        summaries.extend(metrics)
        contrasts.extend(intervals)
        predictions.append(oof)

    def unpack(frame):
        frame[["training_regime", "model"]] = frame["model"].str.split("__", expand=True)
        return frame
    differences = unpack(pd.DataFrame(contrasts))
    differences[["reference_training_regime", "reference"]] = differences["reference"].str.split("__", expand=True)
    return {
        "performance": unpack(pd.DataFrame(summaries)), "paired_intervals": differences,
        "oof_predictions": unpack(pd.concat(predictions, ignore_index=True)),
    }


def evaluate(run, config_path, output, audit_only):
    plan = load_yaml(config_path)
    model = load_yaml(config_path.parent / plan["model_selection_config"])
    controls = load_yaml(config_path.parent / plan["flexible_controls_config"])
    model = {**model, "solver": controls["solver"], "symmetric_pairs": True}
    cohorts, replies, groups, sources = inputs(run, plan, model)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in audit(cohorts, replies, groups).items():
        table.to_parquet(output / f"{name}.parquet", index=False)
        if name == "cohort_sizes":
            print(table.to_string(index=False), flush=True)
    metadata = {
        "plan": plan, "model_selection": model, "feature_groups": groups, "models": MODELS, "comparisons": CONTRASTS,
        "pair_accuracy_tie_credit": 0.5,
        "control_transforms": {"spline_knots": controls["spline_knots"], "spline_degree": controls["spline_degree"],
                               "length": "raw word count and log1p word-count spline",
                               "timing": "log1p delay in minutes and its spline"},
        "input_sha256": {str(path): input_fingerprint(path) for path in sources.values()},
    }
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if audit_only:
        return
    with threadpool_limits(limits=1):
        probabilities, diagnostics = fit_models(cohorts, replies, groups, controls, model)
        outputs = {**diagnostics, **score_models(cohorts, probabilities)}
    for name, table in outputs.items():
        table.to_parquet(output / f"{name}.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    evaluate(args.run, args.config, args.output or args.run / "predictive/argument_length_regimes", args.audit_only)
