"""Measure annotation agreement, prevalence, and availability."""

from itertools import combinations

import numpy as np
import pandas as pd

from feature_aggregator import ratio


def _comparison(left, right, kind, scale, axis=None):
    valid = np.isfinite(left) & np.isfinite(right)
    count = valid.sum(axis=axis)
    same = (valid & (left == right)).sum(axis=axis)
    distance = np.where(valid, np.abs(left - right), 0).sum(axis=axis)
    difference = ratio(distance, count)
    result = {
        "comparable": count,
        "exact_agreement": ratio(same, count),
        "mean_absolute_difference": difference,
    }
    if kind == "binary":
        both_positive = (valid & (left == 1) & (right == 1)).sum(axis=axis)
        discordant = count - same
        result["positive_agreement"] = ratio(2 * both_positive, 2 * both_positive + discordant)
    elif kind == "ordinal":
        result["weighted_agreement"] = 1 - difference / scale
    return result


def ordinal_range(definition):
    scores = list(definition["scoring_rubric"])
    return max(scores) - min(scores)


def within_model(replies, arrays, features):
    """Summarize all unordered run pairs, pooled and by reply."""
    pooled, prevalence, per_reply = [], [], []
    for model, values in arrays.items():
        first, second = zip(*combinations(range(values.shape[1]), 2))
        for index, (name, definition) in enumerate(features.items()):
            kind = definition["type"]
            feature = values[:, :, index]
            left, right = feature[:, first], feature[:, second]
            scale = ordinal_range(definition) if kind == "ordinal" else None
            keys = {"model_name": model, "feature": name, "feature_type": kind}
            valid = np.isfinite(feature)
            observed = feature[valid]
            counts = valid.sum(axis=1)
            means = ratio(np.nansum(feature, axis=1), counts)
            std = np.sqrt(ratio(np.nansum((feature - means[:, None]) ** 2, axis=1), np.maximum(counts - 1, 0)))
            nonzero = ((feature != 0) & valid).sum(axis=1)
            pooled.append({
                **keys, "planned_run_pairs": left.size,
                "mean": observed.mean() if observed.size else np.nan,
                "standard_deviation": observed.std(ddof=1) if observed.size > 1 else np.nan,
                "mean_within_reply_standard_deviation": std[np.isfinite(std)].mean()
                if np.isfinite(std).any() else np.nan,
                **_comparison(left, right, kind, scale),
            })
            prevalence.append({
                **keys, "planned_annotations": feature.size, "valid_annotations": observed.size,
                "nonzero_annotations": nonzero.sum(), "nonzero_prevalence": ratio(nonzero.sum(), observed.size),
                "missingness": 1 - observed.size / feature.size, "reply_coverage": (counts > 0).mean(),
                "detection_frequency": ratio(nonzero.sum(), observed.size) if kind == "binary" else np.nan,
            })
            per_reply.append(replies.to_frame(index=False).assign(
                **keys, valid_runs=counts, mean=means, standard_deviation=std,
                missingness=1 - counts / feature.shape[1], nonzero_prevalence=ratio(nonzero, counts),
                **_comparison(left, right, kind, scale, axis=1),
            ))
    return pd.DataFrame(pooled), pd.DataFrame(prevalence), pd.concat(per_reply, ignore_index=True)


def cross_model(aggregates, model_names, features):
    """Compare model aggregates on identical replies with valid estimates."""
    metrics = []
    for model_a, model_b in combinations(model_names, 2):
        for name, definition in features.items():
            kind = definition["type"]
            frame = aggregates.loc[aggregates["feature"] == name]
            field = "majority_vote" if kind == "binary" else "mean"
            estimates = frame.pivot(index=["discussion_id", "reply_id"], columns="model_name", values=field)
            left, right = estimates[model_a].to_numpy(), estimates[model_b].to_numpy()
            valid = np.isfinite(left) & np.isfinite(right)
            scale = ordinal_range(definition) if kind == "ordinal" else None
            comparison = _comparison(left, right, kind, scale)
            # Retain frequency differences even when an even number of votes yields a tie.
            averages = frame.pivot(index=["discussion_id", "reply_id"], columns="model_name", values="mean")
            frequency_comparison = _comparison(averages[model_a], averages[model_b], "count", None)
            metrics.append({
                "model_a": model_a, "model_b": model_b, "feature": name, "feature_type": kind,
                "aggregation": field, "total_replies": len(left),
                "nonzero_prevalence_a": ratio((valid & (left != 0)).sum(), valid.sum()),
                "nonzero_prevalence_b": ratio((valid & (right != 0)).sum(), valid.sum()),
                "mean_absolute_detection_frequency_difference":
                    frequency_comparison["mean_absolute_difference"] if kind == "binary" else np.nan,
                **comparison,
            })
    return pd.DataFrame(metrics)
