"""Run the final nested top-k and same-annotator fallback experiments."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_argumentative_features import BASELINES, load_discovery_inputs
from evaluate_full_gemini import P6, compare, nested_oof
from evaluate_predictive_pilot import IDENTIFIERS, input_fingerprint
from explicit_feature_selection import (
    FOCUS, RANKINGS, annotate, choose_annotators, flexible_controls, rankings, reliability_order,
)
from audit_argumentative_discovery import reply_linguistics
from prepare_full_training import EXPERIMENT, FULL
from config_loader import load_yaml
from feature_aggregator import REPLY_KEY, feature_arrays

CONFIG = EXPERIMENT / "config/predictive_final_explicit.yaml"


@dataclass(frozen=True)
class Candidate:
    baseline: str
    representation: str
    method: str
    k: int

    @property
    def name(self):
        return f"{self.baseline}__{self.representation}__{self.method}_{self.k}"


def candidates(scope, recipe):
    variants = []
    for family in BASELINES:
        variants.append(Candidate(family, "baseline", "none", 0))
        if scope == "full_baseline":
            continue
        if scope in {"gemini_native", "hybrid_common"}:
            variants.append(Candidate(family, "gemini", "fixed", 2))
        if scope == "hybrid_native":
            variants.append(Candidate(family, "gemini_first", "all", 25))
        # On the both-complete cohort Gemini-first is exactly Gemini by construction.
        models = {
            "gemini_native": ("gemini",), "hybrid_common": ("gemini", "predictive"),
            "hybrid_native": ("predictive",),
        }[scope]
        for model in models:
            variants.append(Candidate(family, model, "all", 25))
            variants.extend(Candidate(family, model, method, k)
                            for method in RANKINGS for k in recipe["feature_counts"] if k < 25)
    return variants


def pair_support(run, assignments, features, delta):
    support = pd.read_parquet(run / "analysis/feature_support.parquet")
    result = {}
    for annotator, n in (("gemini", 3), ("gpt", 1)):
        given = support.loc[support["model_name"].eq(annotator) & support["scheduled_runs"].eq(n)]
        matrix = given.pivot(index=REPLY_KEY, columns="feature", values="valid_runs")[list(features)]
        pair = []
        for side in ("a", "b"):
            index = pd.MultiIndex.from_arrays([assignments["post_id"], assignments[f"{side}_comment_id"]])
            if (matrix.index.get_indexer(index) < 0).any():
                raise ValueError("Pair requests a reply outside the feature support table.")
            pair.append(matrix.reindex(index).set_axis(assignments.index))
        if not ((pair[0] > 0) & (pair[1] > 0)).eq(delta[annotator].notna()).all().all():
            raise ValueError("Scheduled support disagrees with observed pair differences.")
        result[annotator] = pair
    return result


def provenance(rows, values, source, preferred, support, scope, family, representation, fold):
    packets = []
    for feature in values:
        chosen = source[feature]
        first = preferred[feature]
        gpt, gemini = chosen.eq("gpt"), chosen.eq("gemini")
        sides = {
            f"{side}_valid_runs": support["gemini"][i].loc[rows.index, feature].where(
                gemini, support["gpt"][i].loc[rows.index, feature].where(gpt, 0),
            )
            for i, side in enumerate(("a", "b"))
        }
        packets.append(pd.DataFrame({
            "pair_id": rows["pair_id"], "post_id": rows["post_id"], "scope": scope, "baseline": family,
            "outer_fold": fold, "representation": representation, "feature": feature,
            "preferred_annotator": first, "observed_annotator": chosen,
            "fallback_used": chosen.notna() & chosen.ne(first), "value": values[feature], **sides,
        }))
    return pd.concat(packets, ignore_index=True)


def experiment(scope, assignments, train_cohort, base, ling, delta, support, gemini_runs, features,
               recipe, controls_config, model_config):
    specs = candidates(scope, recipe)
    keys = {item.name: item for item in specs}
    names = list(features)
    feature_sets = {}
    weights_out, preference_rows, provenance_rows, candidates_oof = [], [], [], {}
    complete_all = scope != "hybrid_common"

    def build(train, validation, outer, inner):
        score = assignments.loc[assignments["fold"].eq(outer)] if inner is None and complete_all else validation
        rows = pd.concat([train, score])
        flexible = flexible_controls(train, score, base, ling, controls_config)
        ranks_reliability = reliability_order(train, *gemini_runs, features) if scope != "full_baseline" else []
        designs = {}
        for family in BASELINES:
            baseline = flexible[family]
            policy_values = {}
            for model in dict.fromkeys(item.representation for item in specs if item.baseline == family):
                if model == "baseline":
                    continue
                preferred = (
                    choose_annotators(train, baseline, delta, model_config, recipe) if model == "predictive"
                    else dict.fromkeys(names, "gemini")
                )
                observed, sources = annotate(rows, delta, preferred, fallback=model != "gemini")
                has_grid = any(item.baseline == family and item.representation == model and item.method in RANKINGS for item in specs)
                orders, weights = (
                    rankings(train, baseline, observed, ranks_reliability, model_config, recipe)
                    if has_grid else ({}, {})
                )
                policy_values[model] = observed, orders, weights
                preference_rows.extend({
                    "scope": scope, "baseline": family, "outer_fold": outer, "inner_fold": inner,
                    "representation": model, "feature": name, "preferred_annotator": pref,
                    "training_pairs": len(train),
                } for name, pref in preferred.items())
                if inner is None and model != "gemini":
                    provenance_rows.append(provenance(
                        score, observed.loc[score.index], sources.loc[score.index], preferred, support,
                        scope, family, model, outer,
                    ))
            for item in (s for s in specs if s.baseline == family):
                if item.representation == "baseline":
                    designs[item.name] = baseline
                    continue
                observed, orders, weights = policy_values[item.representation]
                if item.method == "fixed":
                    selected = list(FOCUS)
                elif item.method == "all":
                    selected = names
                else:
                    first = set(orders[item.method][:item.k])
                    selected = [name for name in names if name in first]
                designs[item.name] = baseline.join(observed[selected].add_prefix("argumentative__"))
                feature_sets[outer, inner, item.name] = selected
                if item.method == "l1" and inner is None:
                    weights_out.extend({
                        "scope": scope, "model": item.name, "outer_fold": outer, "feature": name,
                        "ranking_coefficient": weights[name],
                    } for name in selected)
        return designs

    coefficients = []
    def capture(name, outer, fitted, outer_design):
        observed = outer_design.loc[outer_design.index.intersection(assignments.loc[assignments["fold"].eq(outer)].index)]
        valid = observed.notna().all(axis=1)
        if valid.any():
            p = fitted.predict_proba(observed.loc[valid])[:, 1]
            candidates_oof.setdefault(name, []).append(pd.Series(p, index=observed.index[valid]))
        for column, coefficient in zip(outer_design.columns, fitted.named_steps["logisticregression"].coef_[0], strict=True):
            if column.startswith("argumentative__"):
                coefficients.append({"scope": scope, "outer_fold": outer, "model": name,
                                     "feature": column.removeprefix("argumentative__"),
                                     "standardized_coefficient": coefficient})

    oof, inner, tuning, splits = nested_oof(
        train_cohort, keys, model_config, scope, partition_designs=build, on_outer_fit=capture,
    )
    predictions = pd.DataFrame({name: pd.concat(parts) for name, parts in candidates_oof.items()}).reindex(assignments.index)
    coefficient_frame = pd.DataFrame(coefficients)
    selection = []
    for family in BASELINES:
        for representation in dict.fromkeys(item.representation for item in specs if item.method in RANKINGS and item.baseline == family):
            names = {
                item.name for item in specs if item.baseline == family and item.representation == representation
                and item.method in (*RANKINGS, "all")
            }
            chosen = tuning.loc[tuning["model"].isin(names)].assign(
                feature_count=lambda f: f["model"].map(lambda name: keys[name].k)
            ).sort_values(["mean_inner_validation_log_loss", "feature_count", "model"], kind="stable").drop_duplicates("outer_fold")
            nested = f"{family}__{representation}__nested"
            oof[nested] = np.nan
            predictions[nested] = np.nan
            for row in chosen.itertuples():
                outer = row.outer_fold
                oof.loc[train_cohort["fold"].eq(outer), nested] = oof.loc[train_cohort["fold"].eq(outer), row.model]
                take = assignments["fold"].eq(outer)
                predictions.loc[take, nested] = predictions.loc[take, row.model]
                item = keys[row.model]
                fields = feature_sets[outer, None, row.model]
                selection.append({
                    "scope": scope, "baseline": family, "representation": representation,
                    "outer_fold": outer, "selected_candidate": row.model, "ranking_method": item.method,
                    "feature_count": item.k, "penalty": row.penalty, "c": row.c,
                    "mean_inner_validation_log_loss": row.mean_inner_validation_log_loss,
                    "features": fields,
                })
                coefficient_frame = pd.concat([
                    coefficient_frame, coefficient_frame.loc[
                        coefficient_frame.model.eq(row.model) & coefficient_frame.outer_fold.eq(outer)
                    ].assign(model=nested),
                ], ignore_index=True)
    if scope == "hybrid_common":
        for family in BASELINES:
            oof[f"{family}__gemini_first__all_25"] = oof[f"{family}__gemini__all_25"]
    chosen = pd.DataFrame(selection)
    feature_rows = pd.DataFrame([
        {"scope": scope, "outer_fold": outer, "inner_fold": inner_fold, "model": model, "feature": feature,
         "selected_count": len(fields)}
        for (outer, inner_fold, model), fields in feature_sets.items() for feature in fields
    ])
    table = {
        "choices": tuning, "inner_validation": inner, "inner_split_assignments": splits,
        "feature_selection": feature_rows, "nested_choices": chosen, "fold_coefficients": coefficient_frame,
        "l1_ranking_coefficients": pd.DataFrame(weights_out), "annotator_preferences": pd.DataFrame(preference_rows),
        "hybrid_provenance": pd.concat(provenance_rows, ignore_index=True) if provenance_rows else pd.DataFrame(),
    }
    return oof, predictions, table


def contrast_plan(scores):
    contrasts = []
    for family in BASELINES:
        baseline = f"{family}__baseline__none_0"
        group = [name for name in scores if name.startswith(f"{family}__") and name != baseline]
        contrasts.extend((name, baseline, "incremental") for name in group)
        for representation in ("gemini", "predictive"):
            full = f"{family}__{representation}__all_25"
            nested = f"{family}__{representation}__nested"
            if full in scores:
                contrasts.extend((name, full, "compact_vs_full") for name in group
                                 if name.startswith(f"{family}__{representation}__") and name != full)
            fixed = f"{family}__{representation}__fixed_2"
            if fixed in scores and nested in scores:
                contrasts.append((nested, fixed, "nested_vs_exploratory_two"))
        gemini_full = f"{family}__gemini__all_25"
        gemini_nested = f"{family}__gemini__nested"
        for name in group:
            if "__predictive__" in name or "__gemini_first__" in name:
                if name.endswith("__all_25") or name.endswith("__nested"):
                    if gemini_full in scores:
                        contrasts.append((name, gemini_full, "hybrid_vs_gemini_full"))
                    if gemini_nested in scores:
                        contrasts.append((name, gemini_nested, "hybrid_vs_gemini_nested"))
                    fallback_first = f"{family}__gemini_first__all_25"
                    if "__predictive__" in name and fallback_first in scores:
                        contrasts.append((name, fallback_first, "predictive_vs_gemini_first"))
    return contrasts


def report(output, performance, coverage, choices):
    lines = [
        "# Final explicit argumentative representations", "",
        "The Gemini grid uses 3,053 complete training pairs. Direct hybrid comparisons use the same "
        "1,830 both-complete pairs. Full-cohort policies use representation-specific outer fits "
        "and the corresponding full-training baseline prediction where a requested feature is unavailable.", "",
        "Rankings were recomputed in each fitting partition. Reliability combines Gemini's "
        "training-reply coverage with type-specific agreement. Incremental ranking uses the change in "
        "penalized-model training log loss at fixed L2 C = 0.1. L1 ranking uses absolute standardized "
        "coefficients at C = 1, with feature-name tie breaks. Predictive annotator preference uses "
        "paired training-only loss at C = 0.1 on observations common to both annotators. Hybrid "
        "reliability ranks use Gemini's repeated annotations because GPT has one scheduled run. The nested "
        "inner validation separately chooses the ranking method, feature count, and fitted penalty and "
        "C. All 25 ranks yield the same representation at k = 25 and share its fit.", "",
        "The exploratory fixed pair of features is included as a separate comparator. Model-input "
        "selection, scaling and spline fitting do not use outer validation pairs. Confidence intervals "
        "are paired discussion bootstraps over fixed out-of-fold predictions.", "",
        "## Key model performance", "",
        "| Cohort | Baseline and representation | Pairs | ROC-AUC | Accuracy | Log loss | Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    main = performance.loc[
        performance["model"].str.endswith(("none_0", "fixed_2", "all_25", "__nested")) &
        performance["cohort"].isin(["gemini_native", "hybrid_common", "hybrid_native", "full_fallback"])
    ].pivot(index=["cohort", "model", "pairs"], columns="metric", values="estimate")
    for (scope, name, pairs), row in main.iterrows():
        lines.append(f"| {scope.replace('_',' ')} | {name.replace('__',' · ').replace('_',' ')} | {pairs:,} | "
                     f"{row.roc_auc:.4f} | {row.pair_accuracy:.2%} | {row.log_loss:.4f} | {row.brier:.4f} |")
    lines.extend([
        "", "## Full-cohort coverage", "",
        "| Baseline and representation | Pairs served without baseline fallback | Fallback pairs |",
        "| --- | ---: | ---: |",
    ])
    for row in coverage.loc[
        coverage["model"].str.startswith("p6__") & coverage["model"].str.endswith(("all_25", "__nested"))
    ].itertuples():
        lines.append(f"| {row.model.replace('__',' · ').replace('_',' ')} | {row.covered_pairs:,} | {row.fallback_pairs:,} |")
    lines.extend([
        "", "## Nested choices in the primary Gemini cohort", "",
        "| Baseline | Outer fold | Ranking | Features | Penalty | C | Evidence integration | Reasoning development |",
        "| --- | ---: | --- | ---: | --- | ---: | --- | --- |",
    ])
    for row in choices.loc[choices.scope.eq("gemini_native")].sort_values(["baseline", "outer_fold"]).itertuples():
        marks = ["yes" if name in row.features else "no" for name in FOCUS]
        lines.append(f"| {row.baseline} | {row.outer_fold} | {row.ranking_method} | {row.feature_count} | "
                     f"{row.penalty} | {row.c:g} | {marks[0]} | {marks[1]} |")
    lines.extend([
        "", "The paired interval table contains all compact-versus-full and nested-versus-fixed comparisons. "
        "The coverage table reports predictive-policy coverage after fold-specific feature selection and before "
        "baseline fallback. The earlier length-matched sensitivity results remain part of the training report.", "",
    ])
    (output / "final_explicit_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(run, baseline, config_path, output):
    recipe = load_yaml(config_path)
    if (recipe["dataset_split"] != "train" or recipe["feature_counts"] != [2,3,5,10,15,25]
            or recipe["ranking_methods"] != list(RANKINGS)):
        raise ValueError("Unexpected final training-only experiment plan.")
    model_config = load_yaml(config_path.parent / recipe["model_selection_config"])
    controls = load_yaml(config_path.parent / recipe["flexible_controls_config"])
    model_config = {**model_config, "solver": controls["solver"], "symmetric_pairs": True}
    assignments, archive, bases, features, _, delta = load_discovery_inputs(run, baseline, model_config)
    replies, input_paths = reply_linguistics(assignments, archive, baseline)
    base = {name: bases[name] for name in BASELINES}
    names = list(features)
    gemini = delta["gemini"].notna().all(axis=1)
    gpt = delta["gpt"].notna().all(axis=1)
    hybrid = (delta["gemini"].notna() | delta["gpt"].notna()).all(axis=1)
    if gemini.sum() != recipe["gemini_primary_pairs"] or (gemini & gpt).sum() != recipe["hybrid_common_pairs"]:
        raise ValueError("The fixed Gemini and both-complete cohorts changed.")
    runs = pd.read_parquet(run / "analysis/run_features.parquet",
                          columns=[*REPLY_KEY, "model_name", "run_number", *names])
    reply_index, arrays = feature_arrays(runs, names, ["gemini"], 3)
    gemini_runs = (reply_index, arrays["gemini"])
    support = pair_support(run, assignments, features, delta)
    plans = {
        "gemini_native": assignments.loc[gemini], "hybrid_common": assignments.loc[gemini & gpt],
        "hybrid_native": assignments.loc[hybrid], "full_baseline": assignments,
    }
    output.mkdir(parents=True, exist_ok=True)
    tables, perf, changes, all_oof = {}, [], [], []
    extended = {}
    with threadpool_limits(limits=1):
        for scope, cohort in plans.items():
            oof, full_side, artifacts = experiment(
                scope, assignments, cohort, base, replies, delta, support, gemini_runs, features,
                recipe, controls, model_config,
            )
            extended[scope] = full_side
            for artifact, table in artifacts.items():
                if not table.empty:
                    tables.setdefault(artifact, []).append(table)
            if scope != "full_baseline":
                metrics, paired_intervals, predictions = compare(
                    cohort, oof, contrast_plan(oof), cohort=scope, method="nested_tuned",
                )
                perf.extend(metrics)
                changes.extend(paired_intervals)
                all_oof.append(predictions.assign(p6_or_controls_fallback=False))
            print(f"Finished {scope}: {len(cohort):,} pairs, {len(oof.columns)} scored models.", flush=True)
        full = extended["full_baseline"].copy()
        coverage = []
        fallback_flags = pd.DataFrame(index=assignments.index)
        for scope in ("gemini_native", "hybrid_native"):
            for model, scores in extended[scope].items():
                if "__baseline__" in model:
                    continue
                baseline_name = model.split("__")[0] + "__baseline__none_0"
                fallback_flags[model] = scores.isna()
                full[model] = scores.fillna(full[baseline_name])
                coverage.append({
                    "model": model, "training_cohort": scope, "covered_pairs": int(scores.notna().sum()),
                    "fallback_pairs": int(scores.isna().sum()), "total_pairs": len(scores),
                    "coverage": scores.notna().mean(),
                })
        metrics, paired_intervals, predictions = compare(
            assignments, full, contrast_plan(full), cohort="full_fallback", method="nested_tuned",
        )
        perf.extend(metrics)
        changes.extend(paired_intervals)
        fallback = fallback_flags.rename_axis("pair_id").reset_index().melt(
            id_vars="pair_id", var_name="model", value_name="p6_or_controls_fallback",
        )
        predictions = predictions.merge(fallback, on=["pair_id", "model"], how="left", validate="one_to_one")
        all_oof.append(predictions.assign(p6_or_controls_fallback=predictions["p6_or_controls_fallback"].eq(True)))
    performance = pd.DataFrame(perf)
    intervals = pd.DataFrame(changes)
    coverage = pd.DataFrame(coverage)
    for artifact, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_parquet(output / f"{artifact}.parquet", index=False)
    pd.concat(all_oof, ignore_index=True).to_parquet(output / "oof_predictions.parquet", index=False)
    performance.to_parquet(output / "performance.parquet", index=False)
    intervals.to_parquet(output / "paired_intervals.parquet", index=False)
    coverage.to_parquet(output / "coverage.parquet", index=False)
    assignments[IDENTIFIERS].assign(gemini_complete=gemini, both_complete=gemini & gpt,
                                    hybrid_all_feature_complete=hybrid).to_parquet(
        output / "cohort_assignments.parquet", index=False,
    )
    metadata = {
        "config": recipe, "model_selection": model_config,
        "cohort_sizes": {scope: len(rows) for scope, rows in plans.items()},
        "input_sha256": {str(path): input_fingerprint(path) for path in [
            *input_paths, baseline / "oof_predictions.parquet", run / "analysis/run_features.parquet",
            run / "analysis/features_gemini_3.parquet", run / "analysis/features_gpt_1.parquet",
            run / "analysis/feature_support.parquet",
        ]},
    }
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report(output, performance, coverage, pd.concat(tables["nested_choices"], ignore_index=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.config, args.output or args.run / "predictive/final_explicit")
