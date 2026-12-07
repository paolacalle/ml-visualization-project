"""Visualize selected M2 interactions and test the family of directional terms."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import IDENTIFIERS, RESULTS, input_fingerprint, paired, paired_probabilities
from train_additive_splines import fit_model as fit_gam
from train_logistic_variants import fit_logistic, signed_interactions

PREFIX = "a_minus_b_"
WORD_COUNT = PREFIX + "word_count"
LINK = PREFIX + "has_external_link"
SIMILARITY = PREFIX + "op_cosine"
SELECTED = ((WORD_COUNT, LINK), (WORD_COUNT, SIMILARITY))
SELECTED_LABELS = ("Word count × external links", "Word count × OP–reply similarity")
N_DRAWS = 9999
MIN_SUPPORT = 5


def term(first, second):
    return f"{first} × abs({second})"


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))
    return adjusted


def cluster_scores(x, z, outcome, post_ids):
    # RMS scaling preserves the origin and gives both orientations equal scales.
    x = x / np.sqrt(np.mean(x ** 2, axis=0))
    scale = np.sqrt(np.mean(z ** 2, axis=0))
    z = z / np.where(scale > 0, scale, 1)
    null = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=2000, tol=1e-10).fit(x, outcome)
    probability = null.predict_proba(x)[:, 1]
    root_weight = np.sqrt(probability * (1 - probability))
    nuisance, _, rank, _ = np.linalg.lstsq(x * root_weight[:, None], z * root_weight[:, None], rcond=None)
    if rank != x.shape[1]:
        raise ValueError("The linear main effects must be jointly identifiable.")
    efficient = (z - x @ nuisance) * (outcome - probability)[:, None]
    codes, groups = pd.factorize(post_ids)
    if (codes < 0).any():
        raise ValueError("Every pair must have a discussion.")
    contributions = np.zeros((len(groups), z.shape[1]))
    np.add.at(contributions, codes, efficient)
    return contributions


def score_tests(x, signed, outcome, post_ids, main_effects=None):
    features = x.columns.tolist()
    z = signed.drop(columns=features)
    nuisance_design = x.to_numpy() if main_effects is None else main_effects
    contributions = cluster_scores(nuisance_design, z.to_numpy(), outcome, post_ids)
    covariance = contributions.T @ contributions
    observed = contributions.sum(axis=0)
    blocks = [(first, second, [z.columns.get_loc(term(first, second)), z.columns.get_loc(term(second, first))])
              for first, second in combinations(features, 2)]
    blocks.append(("All features", "All features", list(range(z.shape[1]))))
    transforms, statistics, ranks = [], [], []
    for _, _, indices in blocks:
        values, vectors = np.linalg.eigh(covariance[np.ix_(indices, indices)])
        keep = values > max(values[-1], 0) * 1e-10
        whitening = vectors[:, keep] / np.sqrt(values[keep])
        transforms.append(whitening)
        ranks.append(int(keep.sum()))
        statistics.append(float(np.sum((observed[indices] @ whitening) ** 2)))
    exceedances = np.zeros(len(blocks), dtype=int)
    rng = np.random.default_rng(paired.SEED)
    for start in range(0, N_DRAWS, 128):
        count = min(128, N_DRAWS - start)
        signs = 2 * rng.integers(0, 2, size=(count, len(contributions)), dtype=np.int8) - 1
        sampled = signs @ contributions
        for index, (_, _, indices) in enumerate(blocks):
            draw = np.sum((sampled[:, indices] @ transforms[index]) ** 2, axis=1)
            exceedances[index] += int((draw >= statistics[index]).sum())
    rows = []
    for index, (first, second, indices) in enumerate(blocks):
        rows.append({
            "feature_a": first, "feature_b": second, "df": ranks[index],
            "score_statistic": statistics[index], "p_value": (1 + exceedances[index]) / (N_DRAWS + 1),
            "nonzero_pairs": int((np.abs(z.iloc[:, indices].to_numpy()) > 0).any(axis=1).sum()),
        })
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    estimable = table.index[(table.index < len(table) - 1) & table["df"].gt(0)]
    table.loc[estimable, "p_holm"] = holm(table.loc[estimable, "p_value"].to_numpy())
    return table


def additive_nuisance(x, y):
    """Extract the span of the fixed additive basis without using its penalized fit for inference."""
    basis = fit_gam(x, y, n_splines=10, roughness=1.).transform(x)
    left, singular, _ = np.linalg.svd(basis, full_matrices=False)
    return left[:, singular > singular[0] * 1e-10]


def fold_coefficients(pairs, signed, settings, saved):
    y = pairs["a_wins"].to_numpy()
    reports = []
    for fold in sorted(pairs["fold"].unique()):
        check = pairs["fold"].eq(fold)
        model = fit_logistic(signed.loc[~check], y[~check], settings.loc[fold, "selected_C"])
        np.testing.assert_allclose(paired_probabilities(model, signed.loc[check])[0], saved.loc[check, "M2"],
                                   atol=1e-12, rtol=1e-10)
        scaler = model.named_steps["standardscaler"]
        logistic = model.named_steps["logisticregression"]
        reports.extend({
            "interaction": label, "fold": fold, "term": term(first, second),
            "standardized_coefficient": logistic.coef_[0, signed.columns.get_loc(term(first, second))],
            "raw_coefficient": (logistic.coef_[0, signed.columns.get_loc(term(first, second))]
                                / scaler.scale_[signed.columns.get_loc(term(first, second))]),
        } for label, (left, right) in zip(SELECTED_LABELS, SELECTED, strict=True)
            for first, second in ((left, right), (right, left)))
    return pd.DataFrame(reports)


def plot_interactions(x, coefficients, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    records = []
    for ax, label, (left, right) in zip(axes, SELECTED_LABELS, SELECTED, strict=True):
        left_values = x[left].to_numpy()
        right_values = x[right].to_numpy()
        x_limit = np.quantile(np.abs(left_values), .98)
        x_edges = np.linspace(-x_limit, x_limit, 18)
        if right == LINK:
            y_edges = np.arange(-1.5, 2)
        else:
            limit = np.quantile(np.abs(right_values), .98)
            y_edges = np.linspace(-limit, limit, 18)
        counts = np.histogram2d(np.r_[left_values, -left_values], np.r_[right_values, -right_values],
                                bins=(x_edges, y_edges))[0] / 2
        a, b = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2)
        subset = coefficients.loc[coefficients["interaction"].eq(label)]
        slopes = subset.groupby("term")["raw_coefficient"].mean()
        contribution = slopes[term(left, right)] * a * abs(b) + slopes[term(right, left)] * b * abs(a)
        supported = counts.T >= MIN_SUPPORT
        plotted = np.ma.masked_where(~supported, contribution)
        limit = max(1e-9, float(np.abs(plotted).max()))
        chart = ax.pcolormesh(x_edges, y_edges, plotted, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit))
        fig.colorbar(chart, ax=ax, label="Interaction contribution to log odds")
        ax.set_facecolor("#e9edef")
        ax.set(title=label, xlabel="A-minus-B word-count gap",
               ylabel="A-minus-B link indicator" if right == LINK else "A-minus-B cosine similarity gap")
        if right == LINK:
            ax.set_yticks([-1, 0, 1])
        records.append(pd.DataFrame({
            "interaction": label, "word_count_gap": a.ravel(), "other_gap": b.ravel(),
            "mirrored_pair_count": counts.T.ravel(), "supported": supported.ravel(),
            "mean_log_odds_contribution": contribution.ravel(),
        }))
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return pd.concat(records, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-run", type=Path)
    args = parser.parse_args()
    run = args.comparison_run or sorted(RESULTS.glob("*/comparison_metadata.json"))[-1].parent
    manifest = json.loads((run / "comparison_metadata.json").read_text())
    source = RESULTS / manifest["setup_run"] / "frozen_p6_training_pairs.parquet"
    if manifest["split"] != "train" or input_fingerprint(source) != manifest["frozen_pairs_sha256"]:
        raise ValueError("Expected the frozen training-only comparison inputs.")
    pairs = pd.read_parquet(source)
    features = json.loads((source.parent / "setup_metadata.json").read_text())["features"]
    x = pairs[features]
    signed = signed_interactions(x)
    saved = pd.read_parquet(run / "oof_predictions.parquet")
    pd.testing.assert_frame_equal(pairs[IDENTIFIERS], saved[IDENTIFIERS])
    settings = pd.read_csv(RESULTS / manifest["runs"]["logistic"] / "outer_folds.csv")
    settings = settings.loc[settings["model"].eq("M2")].set_index("outer_fold")
    outcome = pairs["a_wins"].to_numpy()
    with threadpool_limits(limits=1):
        tests = score_tests(x, signed, outcome, pairs["post_id"])
        smooth = additive_nuisance(x, outcome)
        sensitivity = score_tests(x, signed, outcome, pairs["post_id"], main_effects=smooth)
        coefficients = fold_coefficients(pairs, signed, settings, saved)
    output = run / "feature_interactions"
    output.mkdir(exist_ok=True)
    tests.to_csv(output / "interaction_score_tests.csv", index=False)
    sensitivity.to_csv(output / "interaction_score_tests_additive_null.csv", index=False)
    coefficients.to_csv(output / "interaction_fold_coefficients.csv", index=False)
    grid = plot_interactions(x, coefficients, output / "selected_interactions.png")
    grid.to_csv(output / "interaction_grid.csv", index=False)
    (output / "interaction_metadata.json").write_text(json.dumps({
        "phase": "4B", "split": "train", "draws": N_DRAWS, "seed": paired.SEED,
        "pairs": len(pairs), "discussions": pairs["post_id"].nunique(), "pair_tests": len(tests) - 1,
        "null": "unpenalized logistic main effects with zero intercept", "multiplicity": "Holm across unordered pairs",
        "sensitivity_null": "unpenalized refit on the span of the fixed 10-spline odd additive basis with zero intercept",
        "additive_nuisance_rank": smooth.shape[1],
        "selected_pairs": SELECTED, "minimum_plot_support": MIN_SUPPORT,
    }, indent=2) + "\n")
    print(tests.sort_values("p_value").head(12).round(5).to_string(index=False))
    print(tests.tail(1).round(5).to_string(index=False))
    print("Smooth additive null")
    print(sensitivity.sort_values("p_value").head(3).round(5).to_string(index=False))
    print(sensitivity.tail(1).round(5).to_string(index=False))
    print(coefficients.round(6).to_string(index=False))
    print(f"Saved interaction analysis to {output}")


if __name__ == "__main__":
    main()
