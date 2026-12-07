"""Evaluate every nonempty subset of repeated annotations."""

from itertools import combinations

import numpy as np
import pandas as pd

from feature_aggregator import aggregate, ratio


def _distances(left, right):
    """Return sufficient statistics pooled over subset and reply dimensions."""
    valid = np.isfinite(left) & np.isfinite(right)
    return np.where(valid, np.abs(left - right), 0).sum(axis=(0, 1)), valid.sum(axis=(0, 1))


def _reversals(left, right):
    comparable = (np.abs(left) == 1) & (np.abs(right) == 1)
    return ((left == -right) & comparable).sum(axis=(0, 1)), comparable.sum(axis=(0, 1))


def _pair_order(means, winning, losing):
    return np.sign(means[:, winning] - means[:, losing])


def _subset_variation(subsets):
    valid = np.isfinite(subsets).sum(axis=0)
    mean = ratio(np.nansum(subsets, axis=0), valid)
    variance = ratio(np.nansum((subsets - mean) ** 2, axis=0), valid)
    return ratio(np.nansum(np.sqrt(variance), axis=0), (valid > 0).sum(axis=0))


def _disjoint_indices(subsets):
    pairs = [
        (i, j) for i, j in combinations(range(len(subsets)), 2)
        if set(subsets[i]).isdisjoint(subsets[j])
    ]
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T


def analyze_stability(replies, arrays, pairs, features):
    """Compare to the full-run reference and to same-size disjoint subsets."""
    winning = replies.get_indexer(zip(pairs["discussion_id"], pairs["winning_reply_id"]))
    losing = replies.get_indexer(zip(pairs["discussion_id"], pairs["losing_reply_id"]))
    if (winning < 0).any() or (losing < 0).any():
        raise ValueError("The pair manifest references a reply outside the extraction manifest.")
    names = list(features)
    binary = np.array([features[name]["type"] == "binary" for name in names])
    feature_results, pair_results = [], []
    for model, values in arrays.items():
        repeats = values.shape[1]
        full = aggregate(values)
        reference_order = _pair_order(full.mean[None], winning, losing)
        for size in range(1, repeats + 1):
            subsets = list(combinations(range(repeats), size))
            summaries = [aggregate(values[:, subset]) for subset in subsets]
            means = np.stack([summary.mean for summary in summaries])
            majorities = np.stack([summary.majority for summary in summaries])
            orders = _pair_order(means, winning, losing)
            delta, comparable = _distances(means, full.mean[None])
            majority_flips, majority_comparable = _reversals(
                2 * majorities - 1, 2 * full.majority[None] - 1,
            )
            pair_flips, pair_comparable = _reversals(orders, reference_order)
            first, second = _disjoint_indices(subsets)
            disjoint_delta, disjoint_comparable = _distances(means[first], means[second])
            disjoint_majority_flips, disjoint_majority_comparable = _reversals(
                2 * majorities[first] - 1, 2 * majorities[second] - 1,
            )
            disjoint_pair_flips, disjoint_pair_comparable = _reversals(orders[first], orders[second])
            coverage = np.isfinite(means)
            key = {
                "model_name": model, "run_count": size, "subsets": len(subsets),
                "disjoint_subset_pairs": len(first), "feature": names,
            }
            feature_results.append(pd.DataFrame({
                **key, "feature_type": [features[name]["type"] for name in names],
                "mean_absolute_change": ratio(delta, comparable),
                "absolute_change_sum": delta, "comparable": comparable,
                "mean_across_subset_std": _subset_variation(means),
                "majority_flip_rate": np.where(binary, ratio(majority_flips, majority_comparable), np.nan),
                "majority_flips": np.where(binary, majority_flips, 0),
                "majority_comparable": np.where(binary, majority_comparable, 0),
                "majority_ties": np.where(binary, (means == 0.5).sum(axis=(0, 1)), 0),
                "feature_coverage": coverage.mean(axis=(0, 1)),
                "complete_reply_coverage": coverage.all(axis=2).mean(),
                "any_feature_reply_coverage": coverage.any(axis=2).mean(),
                "disjoint_mean_absolute_change": ratio(disjoint_delta, disjoint_comparable),
                "disjoint_comparable": disjoint_comparable,
                "disjoint_majority_flip_rate": np.where(
                    binary, ratio(disjoint_majority_flips, disjoint_majority_comparable), np.nan,
                ),
                "disjoint_majority_comparable": np.where(binary, disjoint_majority_comparable, 0),
            }))
            pair_results.append(pd.DataFrame({
                **key, "feature_type": [features[name]["type"] for name in names],
                "matched_pairs": len(pairs), "ranking_flips": pair_flips,
                "comparable_rankings": pair_comparable,
                "ranking_flip_rate": ratio(pair_flips, pair_comparable),
                "pair_feature_coverage": np.isfinite(orders).mean(axis=(0, 1)),
                "complete_pair_coverage": np.isfinite(orders).all(axis=2).mean(),
                "tied_rankings": (orders == 0).sum(axis=(0, 1)),
                "disjoint_ranking_flip_rate": ratio(disjoint_pair_flips, disjoint_pair_comparable),
                "disjoint_comparable_rankings": disjoint_pair_comparable,
            }))
    stability = pd.concat(feature_results, ignore_index=True)
    pair_stability = pd.concat(pair_results, ignore_index=True)
    for frame, field in ((stability, "feature_coverage"), (pair_stability, "pair_feature_coverage")):
        frame[f"marginal_{field}_gain"] = frame.groupby(["model_name", "feature"])[field].diff()
    return stability, pair_stability


def pooled_stability(features, pairs):
    """Pool eligible comparisons for the repeat-count decision."""
    rows = []
    for (model, size), frame in features.groupby(["model_name", "run_count"]):
        binary = frame.loc[frame["feature_type"] == "binary"]
        matched = pairs.loc[(pairs["model_name"] == model) & (pairs["run_count"] == size)]
        rows.append({
            "model_name": model, "run_count": size, "subsets": frame["subsets"].iloc[0],
            "binary_mean_absolute_change": ratio(binary["absolute_change_sum"].sum(), binary["comparable"].sum()),
            "majority_flip_rate": ratio(binary["majority_flips"].sum(), binary["majority_comparable"].sum()),
            "ranking_flip_rate": ratio(matched["ranking_flips"].sum(), matched["comparable_rankings"].sum()),
            "decisive_majority_comparisons": binary["majority_comparable"].sum(),
            "decisive_ranking_comparisons": matched["comparable_rankings"].sum(),
            "feature_coverage": frame["feature_coverage"].mean(),
            "complete_reply_coverage": frame["complete_reply_coverage"].iloc[0],
            "complete_pair_coverage": matched["complete_pair_coverage"].iloc[0],
            "disjoint_binary_mean_absolute_change": ratio(
                (binary["disjoint_mean_absolute_change"] * binary["disjoint_comparable"]).sum(),
                binary["disjoint_comparable"].sum(),
            ),
            "disjoint_majority_flip_rate": ratio(
                (binary["disjoint_majority_flip_rate"] * binary["disjoint_majority_comparable"]).sum(),
                binary["disjoint_majority_comparable"].sum(),
            ),
            "disjoint_ranking_flip_rate": ratio(
                (matched["disjoint_ranking_flip_rate"] * matched["disjoint_comparable_rankings"]).sum(),
                matched["disjoint_comparable_rankings"].sum(),
            ),
        })
    return pd.DataFrame(rows)
