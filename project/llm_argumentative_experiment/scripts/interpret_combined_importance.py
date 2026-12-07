"""Compute matched permutation, refit, and contribution importance for training folds."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from evaluate_predictive_pilot import METRICS, discussion_weights, input_fingerprint, metric_values, statistics
from explicit_feature_selection import FOCUS
from fit_combined_importance import FULL, MODELS, OUTPUT_NAME, REGIMES, original_name

LOSS_INDEX = METRICS.index("log_loss")
AUC_INDEX = METRICS.index("roc_auc")
SIGN = np.array([1 if metric in ("log_loss", "brier") else -1 for metric in METRICS])


def donor_maps(rows, rng, repeats):
    """Exchange identical discussion topologies and transfer the donor's canonical edge orientation."""
    blocks = defaultdict(list)
    location = {key: i for i, key in enumerate(rows.index)}
    for _, discussion in rows.groupby("post_id", sort=True):
        ordered = sorted(set(discussion["a_comment_id"]) | set(discussion["b_comment_id"]))
        ranks = {key: index for index, key in enumerate(ordered)}
        edges = []
        for pair in discussion.itertuples():
            a, b = ranks[pair.a_comment_id], ranks[pair.b_comment_id]
            edges.append((min(a, b), max(a, b), pair.pair_id, 1 if a < b else -1))
        edges.sort()
        signature = tuple((a, b) for a, b, _, _ in edges)
        blocks[signature].append(([location[key] for _, _, key, _ in edges], [sign for _, _, _, sign in edges]))

    index = np.broadcast_to(np.arange(len(rows)), (repeats, len(rows))).copy()
    directions = np.ones_like(index, dtype=np.int8)
    exchangeable = 0
    for group in blocks.values():
        if len(group) < 2:
            continue
        slots, signs = (np.array(values) for values in zip(*group, strict=True))
        exchangeable += slots.size
        for repeat in range(repeats):
            donor = rng.permutation(len(group))
            index[repeat, slots.ravel()] = slots[donor].ravel()
            directions[repeat, slots.ravel()] = (signs * signs[donor]).ravel()
    return index, directions, exchangeable, len(blocks)


def permutation_design(pairs, recipe, output):
    maps, audit, all_rows = {}, [], []
    repeats, seed = recipe["permutation_repeats"], recipe["permutation_seed"]
    for fold, rows in pairs.groupby("fold", sort=True):
        fold_seed = np.random.SeedSequence([seed, int(fold)])
        indices, sign, exchangeable, topologies = donor_maps(rows, np.random.default_rng(fold_seed), repeats)
        swapped = rows.assign(a_comment_id=rows["b_comment_id"], b_comment_id=rows["a_comment_id"])
        reversed_indices, reversed_sign, _, _ = donor_maps(swapped, np.random.default_rng(fold_seed), repeats)
        np.testing.assert_array_equal(indices, reversed_indices)
        np.testing.assert_array_equal(sign, reversed_sign)
        np.testing.assert_array_equal(np.sort(indices, axis=1),
                                      np.broadcast_to(np.arange(len(rows)), indices.shape))
        row_positions = pairs.index.get_indexer(rows.index)
        maps[fold] = indices, sign, row_positions
        pair_ids = rows.index.to_numpy()
        all_rows.append(pd.DataFrame({
            "outer_fold": fold, "repeat": np.arange(repeats).repeat(len(rows)),
            "recipient_pair_id": np.tile(pair_ids, repeats), "donor_pair_id": pair_ids[indices.ravel()],
            "donor_orientation_multiplier": sign.ravel(),
        }))
        audit.append({
            "fold": int(fold), "validation_pairs": len(rows), "validation_discussions": rows["post_id"].nunique(),
            "distinct_edge_topologies": topologies, "exchangeable_pairs": exchangeable,
            "fixed_pairs": len(rows) - exchangeable, "mean_fraction_moved": float(
                (indices != np.arange(len(rows))).mean()), "ab_reversal_preserved": True,
        })
    pd.concat(all_rows, ignore_index=True).to_parquet(output / "permutation_donor_maps.parquet", index=False)
    pd.DataFrame(audit).to_parquet(output / "permutation_audit.parquet", index=False)
    return maps


def bootstrap_plan(pairs, repeats, seed):
    plans = {}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1001]))
    for regime in REGIMES:
        indices = np.arange(len(pairs)) if regime == "unrestricted" else np.flatnonzero(pairs.length_regime.eq(regime))
        rows = pairs.iloc[indices]
        y = rows["a_wins"].to_numpy()
        draws = np.asarray(list(discussion_weights(rows["post_id"])), dtype=float)
        draws = draws[(draws[:, y == 0].sum(axis=1) > 0) & (draws[:, y == 1].sum(axis=1) > 0)]
        repeat_ids = rng.permutation(np.arange(len(draws)) % repeats)
        plans[regime] = (indices, rows, y, draws, repeat_ids)
    return plans


def point_and_draws(y, probabilities, draws, repeat_ids):
    """Use expected per-pair loss for additive metrics and matched-repeat draws for AUC."""
    p = probabilities
    point_repeats = metric_values(y, p, np.ones((1, len(y))), half_credit_ties=True)[0]
    clip = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    taking = np.where(p == 0.5, 0.5, (p >= 0.5) == y)
    loss = -(y * np.log(clip) + (1 - y) * np.log1p(-clip))
    brier = (p - y) ** 2
    additive = np.column_stack([taking.mean(axis=0), loss.mean(axis=0), brier.mean(axis=0)])
    expected_draws = np.empty((len(draws), len(METRICS)))
    expected_draws[:, [0, 2, 3]] = (draws @ additive) / draws.sum(axis=1, keepdims=True)
    for r in np.unique(repeat_ids):
        mask = repeat_ids == r
        expected_draws[mask, AUC_INDEX] = metric_values(
            y, p[r:r+1], draws[mask], half_credit_ties=True,
        )[:, 0, AUC_INDEX]
    return point_repeats, expected_draws


def record(regime, model, target, point, draws, rows, *, repeat_sd=None):
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return [{
        "regime": regime, "model": model, "target": target, "metric": metric,
        "importance": value, "ci_low": bounds[0, col], "ci_high": bounds[1, col],
        "permutation_repeat_sd": repeat_sd[col] if repeat_sd is not None else np.nan,
        "pairs": len(rows), "discussions": rows["post_id"].nunique(), "bootstrap_draws": len(draws),
    } for col, (metric, value) in enumerate(zip(METRICS, point, strict=True))]


def fold_scores(fits, pairs, targets, plans, output):
    cache, coefficients, contributions = {}, [], []
    feature_families = {name: group for group, names in targets.items()
                        if group in ("family_controls", "linguistic_features", "argumentative_counts",
                                     "argumentative_strategies", "argumentative_quality")
                        for name in names}
    for (fold, name), item in fits.items():
        rows = pairs.loc[pairs["fold"].eq(fold)]
        fit, design = item["pipeline"], item["design"].loc[rows.index]
        base = fit.named_steps["standardscaler"]
        logistic = fit.named_steps["logisticregression"]
        normalized = base.transform(design)
        weights = logistic.coef_[0]
        terms = [original_name(term) for term in design.columns]
        logits = fit.decision_function(design)
        contributions_matrix = normalized * weights
        np.testing.assert_allclose(contributions_matrix.sum(axis=1), logits, rtol=0, atol=1e-12)
        group_contrib = pd.DataFrame(contributions_matrix, index=rows.index, columns=terms).T.groupby(
            level=0, sort=False,
        ).sum().T
        group_members = {}
        for target, features in targets.items():
            available = [feature for feature in features if feature in group_contrib]
            if not available:
                continue
            values = group_contrib[available]
            group_members[target] = values.sum(axis=1).to_numpy()
            contributions.append(rows[["pair_id", "post_id", "a_comment_id", "b_comment_id", "fold",
                                       "length_regime", "a_wins"]].assign(
                model=name, target=target, log_odds_a_minus_b=group_members[target],
                sum_absolute_feature_contributions=values.abs().sum(axis=1), prediction_logit=logits,
                log_odds_contribution_actual_winner=group_members[target] * (2 * rows["a_wins"].to_numpy() - 1),
            ))
        for term, feature, value, scale in zip(design.columns, terms, weights, base.scale_, strict=True):
            coefficients.append({"model": name, "fold": fold, "term": term, "feature": feature,
                                 "family": feature_families[feature], "coefficient": float(value),
                                 "training_scale": float(scale)})
        cache[fold, name] = logits, group_members

    terms = pd.DataFrame(coefficients)
    signed = terms.assign(
        absolute=terms["coefficient"].abs(), positive=terms["coefficient"].gt(0),
        negative=terms["coefficient"].lt(0), nonzero=terms["coefficient"].ne(0),
    )
    stats = signed.groupby(["model", "feature", "term"], as_index=False).agg(
        mean_signed=("coefficient", "mean"), mean_absolute=("absolute", "mean"),
        standard_deviation=("coefficient", "std"), positive_folds=("positive", "sum"),
        negative_folds=("negative", "sum"), nonzero_folds=("nonzero", "sum"), folds=("fold", "nunique"),
    )
    stats["nonzero_fraction"] = stats["nonzero_folds"] / stats["folds"]
    stats["sign_consistency_among_nonzero"] = stats[["positive_folds","negative_folds"]].max(axis=1).div(
        stats["nonzero_folds"].replace(0, np.nan),
    )
    blocks = (terms.assign(squared=terms["coefficient"] ** 2, nonzero=terms["coefficient"].ne(0))
              .groupby(["model", "feature", "family", "fold"], as_index=False)
              .agg(squared=("squared", "sum"), terms=("term", "size"), nonzero=("nonzero", "any")))
    blocks["coefficient_l2_norm"] = np.sqrt(blocks.pop("squared"))
    joined = pd.concat(contributions, ignore_index=True)
    block_summary = blocks.groupby(["model", "feature", "family"], as_index=False).agg(
        mean_l2_norm=("coefficient_l2_norm", "mean"), sd_l2_norm=("coefficient_l2_norm", "std"),
        nonzero_folds=("nonzero", "sum"), folds=("fold", "size"),
    )
    block_summary["nonzero_fraction"] = block_summary["nonzero_folds"] / block_summary["folds"]
    complete = joined.assign(absolute_net=joined["log_odds_a_minus_b"].abs()).pivot(
        index="pair_id", columns=["model","target"], values=["absolute_net","sum_absolute_feature_contributions"],
    )
    grouped = []
    for regime, (_, rows, _, weights, _) in plans.items():
        available = complete.loc[rows.index]
        bootstrap = (weights @ available.to_numpy()) / weights.sum(axis=1, keepdims=True)
        mean = available.mean()
        lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
        grouped.append(pd.DataFrame({"mean": mean, "ci_low": lower, "ci_high": upper}).rename_axis(
            ["summary", "model", "target"],
        ).reset_index().assign(regime=regime, pairs=len(rows), discussions=rows["post_id"].nunique()))
    for key, table in {"term_coefficients_by_fold": terms, "term_coefficient_stability": stats,
                       "coefficient_blocks_by_fold": blocks, "coefficient_block_stability": block_summary,
                       "pair_log_odds_contributions": joined,
                       "contribution_summary": pd.concat(grouped, ignore_index=True)}.items():
        table.to_parquet(output / f"{key}.parquet", index=False)
    return cache


def permutation_importance(pairs, baseline, scores, maps, plans, targets, repeats):
    records, draws_cache = [], {}
    references = {}
    for regime, (positions, rows, y, weights, _) in plans.items():
        for model in MODELS:
            original = baseline[model].to_numpy()[positions][None, :]
            reference = metric_values(y, original, weights, half_credit_ties=True)[:, 0, :]
            point = metric_values(y, original, np.ones((1, len(y))), half_credit_ties=True)[0, 0]
            references[model, regime] = point, reference
    for model in MODELS:
        for target in targets:
            if target not in scores[1, model][1]:
                continue
            p = np.empty((repeats, len(pairs)))
            for fold, (indices, signs, positions) in maps.items():
                logit, incoming = scores[fold, model]
                block = incoming[target]
                replacement = block[indices] * signs
                perturbed = logit - block + replacement
                reversed_perturbation = -logit + block + (-block)[indices] * signs
                np.testing.assert_array_equal(perturbed, -reversed_perturbation)
                np.testing.assert_allclose(expit(perturbed) + expit(reversed_perturbation), 1, atol=1e-12, rtol=0)
                p[:, positions] = expit(perturbed)
            for regime, (positions, rows, y, weights, repeat_ids) in plans.items():
                point, draws = point_and_draws(y, p[:, positions], weights, repeat_ids)
                ref, ref_draws = references[model, regime]
                change = SIGN * (point - ref)
                draw_change = SIGN * (draws - ref_draws)
                estimate = change.mean(axis=0)
                records.extend(record(regime, model, target, estimate, draw_change, rows,
                                      repeat_sd=change.std(axis=0, ddof=1)))
                draws_cache[regime, model, target] = estimate, draw_change
        print(f"Completed paired permutation summaries for {model}.", flush=True)
    return pd.DataFrame(records), draws_cache


def drop_importance(baseline, ablations, plan, plans):
    records, cached = [], {}
    for regime, (positions, rows, _, _, _) in plans.items():
        selected = baseline.join(ablations).iloc[positions]
        estimate, draws = statistics(rows, selected.to_numpy().T, half_credit_ties=True)
        locations = {name: idx for idx, name in enumerate(selected)}
        for row in plan.itertuples():
            kept, dropped = locations[row.model], locations[row.prediction_column]
            point = SIGN * (estimate[dropped] - estimate[kept])
            difference = SIGN * (draws[:, dropped] - draws[:, kept])
            records.extend(record(regime, row.model, row.target, point, difference, rows))
            cached[regime, row.model, row.target] = point, difference
    return pd.DataFrame(records), cached


def paired_importance_comparisons(store, plans, targets):
    shifts, joint = [], []
    for regime, (_, pairs, _, _, _) in plans.items():
        for reference, candidate in combinations(MODELS, 2):
            for target in targets:
                left, right = (regime, reference, target), (regime, candidate, target)
                if left not in store or right not in store:
                    continue
                point_a, draws_a = store[left]
                point_b, draws_b = store[right]
                shifts.extend({**row, "reference_model": reference} for row in record(
                    regime, candidate, target, point_b - point_a, draws_b - draws_a, pairs,
                ))
        for model in MODELS:
            k = [(regime, model, name) for name in ("focus_joint", *FOCUS)]
            if k[0] not in store:
                continue
            (both, both_draws), (first, draws_1), (second, draws_2) = (store[key] for key in k)
            for label, point, draws in (
                ("joint_minus_evidence", both - first, both_draws - draws_1),
                ("joint_minus_reasoning", both - second, both_draws - draws_2),
                ("joint_minus_sum_of_individual", both - first - second, both_draws - draws_1 - draws_2),
            ):
                joint.extend(record(regime, model, label, point, draws, pairs))
    return pd.DataFrame(shifts), pd.DataFrame(joint)


def performance(baseline, plans):
    result, contrasts = [], []
    for regime, (positions, rows, _, _, _) in plans.items():
        point, resampled = statistics(rows, baseline.iloc[positions].to_numpy().T, half_credit_ties=True)
        for i, model in enumerate(baseline):
            result.extend(record(regime, model, "model_performance", point[i], resampled[:, i], rows))
        for i, j in combinations(range(len(baseline.columns)), 2):
            contrasts.extend({**row, "reference_model": baseline.columns[i]} for row in record(
                regime, baseline.columns[j], "model_difference", point[j] - point[i],
                resampled[:, j] - resampled[:, i], rows,
            ))
    return (pd.DataFrame(result).rename(columns={"importance": "estimate"}),
            pd.DataFrame(contrasts).rename(columns={"importance": "difference"}))


def analyze(output):
    protocol = json.loads((output / "protocol.json").read_text())
    fit_path = output / "reference_outer_fits.joblib"
    if protocol["outer_fit_sha256"] != input_fingerprint(fit_path):
        raise ValueError("The training-only outer models changed before interpretation.")
    pairs = pd.read_parquet(output / "pair_assignments.parquet").set_index("pair_id", drop=False)
    baseline = pd.read_parquet(output / "reference_oof.parquet").set_index("pair_id").loc[pairs.index]
    removed = pd.read_parquet(output / "ablation_oof.parquet").set_index("pair_id").loc[pairs.index]
    drop_settings = pd.read_parquet(output / "ablation_plan.parquet")
    fits = joblib.load(fit_path)
    recipe, targets = protocol["recipe"], protocol["targets"]
    maps = permutation_design(pairs, recipe, output)
    with threadpool_limits(limits=1):
        plans = bootstrap_plan(pairs, recipe["permutation_repeats"], recipe["permutation_seed"])
        scores = fold_scores(fits, pairs, targets, plans, output)
        for (fold, model), (logit, _) in scores.items():
            np.testing.assert_allclose(expit(logit), baseline.loc[pairs["fold"].eq(fold), model], atol=1e-12)
        perf, performance_changes = performance(baseline, plans)
        drop, drop_cache = drop_importance(baseline, removed, drop_settings, plans)
        perm, perm_cache = permutation_importance(pairs, baseline, scores, maps, plans, targets,
                                                   recipe["permutation_repeats"])
        for method, table, briefs in (("permutation", perm, perm_cache), ("drop_column", drop, drop_cache)):
            shifts, joint = paired_importance_comparisons(briefs, plans, targets)
            table.to_parquet(output / f"{method}_importance.parquet", index=False)
            shifts.to_parquet(output / f"{method}_shared_predictor_changes.parquet", index=False)
            joint.to_parquet(output / f"{method}_evidence_reasoning_joint.parquet", index=False)
        perf.to_parquet(output / "reference_performance.parquet", index=False)
        performance_changes.to_parquet(output / "reference_paired_performance_changes.parquet", index=False)
    print("Finished held-fold perturbations, refit comparisons, and attribution checks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL / "predictive" / OUTPUT_NAME)
    analyze(parser.parse_args().output)
