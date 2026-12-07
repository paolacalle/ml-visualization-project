"""Training-only ranking and same-annotator pair construction for the final experiments."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from evaluate_argument_length_sensitivity import REPLY_KEY, TIMING, WORD, pair_keys, spline
from evaluate_full_gemini import fit_classifier
from evaluate_predictive_pilot import pair_differences
from reliability_analysis import within_model

FOCUS = ("evidence_integration", "reasoning_development")
RANKINGS = ("reliability", "incremental", "l1")
POLICIES = ("gemini", "gemini_first", "predictive")


def flexible_controls(train, score, base, replies, config):
    fit_keys = pair_keys(train)
    rows = pd.concat([train, score])
    keys = pair_keys(rows)
    if not fit_keys.intersection(pair_keys(score)).empty:
        raise ValueError("A reply crossed training and scoring groups.")
    data = replies.loc[keys]
    length = np.log1p(data[[WORD]].to_numpy())
    timing = data[[TIMING]].to_numpy()
    mask = keys.isin(fit_keys)
    first = spline(length[mask], config).transform(length)
    second = spline(timing[mask], config).transform(timing)
    values = pd.DataFrame(
        np.column_stack((first, second)), index=keys,
        columns=[f"log_length_spline_{i}" for i in range(first.shape[1])]
                + [f"log_timing_spline_{i}" for i in range(second.shape[1])],
    )
    pairs = pair_differences(rows, values)
    return {name: matrix.loc[rows.index].join(pairs) for name, matrix in base.items()}


def reliability_order(train, replies, values, features):
    indices = replies.get_indexer(pair_keys(train))
    if (indices < 0).any():
        raise ValueError("Training replies are missing from the frozen Gemini run grid.")
    scores, coverage, _ = within_model(
        replies[indices], {"gemini": values[indices]}, features,
    )
    table = scores.merge(coverage, on=["model_name", "feature", "feature_type"])
    agreement = table["positive_agreement"].where(table.feature_type.eq("binary"),
                 table["weighted_agreement"].where(table.feature_type.eq("ordinal"),
                 1 / (1 + table["mean_absolute_difference"])))
    # A feature must be repeatable and available. Missing agreement carries no reliability evidence.
    return table.assign(score=agreement.fillna(0) * table["reply_coverage"]).sort_values(
        ["score", "reply_coverage", "feature"], ascending=[False, False, True],
    )["feature"].tolist()


def training_loss(baseline, feature, train, config, c):
    matrix = baseline.assign(candidate=feature) if feature is not None else baseline
    fitted = fit_classifier(matrix, train, config, "l2", c)
    return log_loss(train["a_wins"], fitted.predict_proba(matrix.loc[train.index])[:, 1], labels=[0, 1])


def choose_annotators(train, baseline, delta, config, recipe):
    """Choose an annotator using identical training observations for both models."""
    preferred = {}
    for name in delta["gemini"]:
        complete = delta["gemini"].loc[train.index, name].notna() & delta["gpt"].loc[train.index, name].notna()
        matched = train.loc[complete]
        preferred[name] = "gemini"
        if len(matched) >= recipe["minimum_matched_pairs_for_gpt_choice"] and matched["a_wins"].nunique() == 2:
            loss = {
                model: training_loss(baseline, delta[model][name], matched, config, recipe["ranking_logistic_c"])
                for model in ("gemini", "gpt")
            }
            if loss["gpt"] < loss["gemini"]:
                preferred[name] = "gpt"
    return preferred


def annotate(rows, delta, preferred, *, fallback):
    """Use a single annotator's two valid sides or leave the pairwise feature missing."""
    values = {}
    source = {}
    for name, first in preferred.items():
        alternate = "gpt" if first == "gemini" else "gemini"
        primary = delta[first].loc[rows.index, name]
        backup = delta[alternate].loc[rows.index, name]
        use_backup = primary.isna() & backup.notna() & fallback
        values[name] = primary.where(~use_backup, backup)
        source[name] = np.where(primary.notna(), first, np.where(use_backup, alternate, None))
    return pd.DataFrame(values, index=rows.index), pd.DataFrame(source, index=rows.index)


def rankings(train, baseline, observed, reliability, config, recipe):
    if observed.loc[train.index].isna().any().any():
        raise ValueError("Ranking requires complete representation values on the fitting cohort.")
    # Missingness and models on other folds cannot affect these rankings.
    losses = {
        feature: training_loss(baseline, observed[feature], train, config, recipe["ranking_logistic_c"])
        for feature in observed.columns
    }
    incremental = sorted(losses, key=lambda name: (losses[name], name))
    fitted = fit_classifier(baseline.join(observed), train, config, "l1", recipe["l1_ranking_c"])
    weights = dict(zip(observed.columns, fitted.named_steps["logisticregression"].coef_[0][-len(observed.columns):]))
    order = sorted(weights, key=lambda name: (-abs(weights[name]), name))
    # Exact top-k is preserved. Tied coefficients are ordered by feature name.
    return {"reliability": reliability, "incremental": incremental, "l1": order}, weights
