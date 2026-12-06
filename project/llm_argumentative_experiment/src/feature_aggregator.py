"""Combine repeated feature annotations without filling missing values."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

REPLY_KEY = ["discussion_id", "reply_id"]


def ratio(numerator, denominator):
    """Return NaN for rates with no eligible observations."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    value = np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0,
    )
    return value.item() if value.ndim == 0 else value


@dataclass
class Aggregate:
    mean: np.ndarray
    majority: np.ndarray
    valid_runs: np.ndarray


def aggregate(values):
    """Aggregate a reply × run × feature array over the run axis."""
    counts = np.isfinite(values).sum(axis=1)
    means = ratio(np.nansum(values, axis=1), counts)
    majority = np.where(means == 0.5, np.nan, (means > 0.5).astype(float))
    majority[counts == 0] = np.nan
    return Aggregate(means, majority, counts)


def feature_arrays(runs, feature_names, model_names, run_count):
    """Align each model's runs and replies on the same complete grid."""
    replies = pd.MultiIndex.from_frame(runs[REPLY_KEY].drop_duplicates().sort_values(REPLY_KEY))
    slots = pd.MultiIndex.from_tuples(
        [(discussion, reply, run) for discussion, reply in replies for run in range(1, run_count + 1)],
        names=[*REPLY_KEY, "run_number"],
    )
    arrays = {}
    for name in model_names:
        frame = runs.loc[runs["model_name"] == name].set_index(slots.names)
        if len(frame) != len(slots) or set(frame.index) != set(slots):
            raise ValueError(f"Incomplete or duplicated task grid for {name}.")
        arrays[name] = frame.reindex(slots)[feature_names].to_numpy(dtype=float).reshape(
            len(replies), run_count, len(feature_names)
        )
    return replies, arrays


def aggregate_features(replies, arrays, features):
    """Export primary and secondary statistics and feature vectors by model."""
    names = list(features)
    rows = []
    wide = {}
    for model, values in arrays.items():
        summary = aggregate(values)
        wide[model] = pd.DataFrame(summary.mean, columns=names, index=replies)
        for position, name in enumerate(names):
            kind = features[name]["type"]
            observations = values[:, :, position]
            counts = summary.valid_runs[:, position]
            means = summary.mean[:, position]
            majority = np.full(len(replies), np.nan)
            deviation = majority.copy()
            median = majority.copy()
            if kind == "binary":
                majority = summary.majority[:, position]
            elif kind == "count":
                squared = np.nansum((observations - means[:, None]) ** 2, axis=1)
                deviation = np.sqrt(ratio(squared, np.maximum(counts - 1, 0)))
            elif kind == "ordinal":
                available = counts > 0
                median[available] = np.nanmedian(observations[available], axis=1)
            rows.append(replies.to_frame(index=False).assign(
                model_name=model, feature=name, feature_type=kind, mean=means, majority_vote=majority,
                standard_deviation=deviation, median=median, valid_runs=counts,
                majority_tied=(kind == "binary") & (means == 0.5),
            ))
    combined = pd.concat([frame.add_prefix(f"{model}__") for model, frame in wide.items()], axis=1)
    # Addition propagates missing model estimates, keeping each average a two-model value.
    averaged = sum(wide.values()) / len(wide)
    matrices = {**wide, "concatenated": combined, "averaged": averaged}
    return pd.concat(rows, ignore_index=True), matrices
