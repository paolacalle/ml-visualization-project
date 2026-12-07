"""Compare the learned additive log-odds curves for tuned LR and the GAM."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from setup_classifier_comparison import IDENTIFIERS, RESULTS, input_fingerprint, paired_probabilities
from train_additive_splines import fit_model as fit_gam
from train_logistic_variants import fit_logistic

DISPLAY_FEATURES = {
    "a_minus_b_word_count": ("Word count", "Word-count gap (words)"),
    "a_minus_b_mean_content_word_zipf": ("Content-word frequency", "Mean Zipf score gap"),
    "a_minus_b_log1p_reply_delay_minutes": ("Reply delay", "Log reply-delay gap"),
    "a_minus_b_net_sentiment": ("Net positive sentiment", "Net sentiment gap"),
    "a_minus_b_op_cosine": ("OP–reply similarity", "Cosine similarity gap"),
    "a_minus_b_has_external_link": ("External links", "Link indicator gap"),
}
ABSOLUTE_QUANTILE = .98
GRID_POINTS = 121


def curve_design(features, feature, values):
    probe = pd.DataFrame(0., index=np.arange(len(values)), columns=features)
    probe[feature] = values
    return probe


def feature_effect(linear, gam, probe, feature):
    zero = probe.iloc[:1] * 0.
    base = linear.decision_function(probe) - linear.decision_function(zero)[0]
    gam_logit = gam.model.decision_function(gam.transform(probe))
    gam_logit -= gam.model.decision_function(gam.transform(zero))[0]
    position = probe.columns.get_loc(feature)
    main = probe[feature].to_numpy() / gam.scaler.scale_[position] * gam.model.coef_[0, position]
    return base, gam_logit, gam_logit - main


def compare_shapes(pairs, features, logistic_folds, gam_folds, saved):
    x = pairs[features]
    y = pairs["a_wins"].to_numpy()
    grids = {}
    for feature in features:
        values = x[feature].to_numpy(dtype=float)
        if np.unique(np.r_[values, -values]).size <= 3:
            grids[feature] = np.unique(np.r_[values, -values, 0.])
        else:
            maximum = abs(values)
            limit = np.quantile(maximum, ABSOLUTE_QUANTILE)
            grids[feature] = np.linspace(-limit, limit, GRID_POINTS)

    curves, effects = [], []
    for fold in sorted(pairs["fold"].unique()):
        validation = pairs["fold"].eq(fold)
        train = ~validation
        lr_settings = logistic_folds.loc[fold]
        gam_settings = gam_folds.loc[fold]
        lr = fit_logistic(x.loc[train], y[train], lr_settings["selected_C"])
        gam = fit_gam(x.loc[train], y[train], int(gam_settings["selected_splines"]), gam_settings["selected_roughness"])
        for name, model in [("M1", lr), ("M3", gam)]:
            reproduced, _, _ = paired_probabilities(model, x.loc[validation])
            np.testing.assert_allclose(reproduced, saved.loc[validation, name], atol=1e-12, rtol=1e-10)
        sample = x.loc[validation].iloc[:16]
        reconstructed = np.zeros((2, len(sample)))
        for feature, grid in grids.items():
            probe = curve_design(features, feature, grid)
            linear_effect, gam_effect, spline_effect = feature_effect(lr, gam, probe, feature)
            curves.append(pd.DataFrame({
                "feature": feature, "fold": fold, "difference": grid, "linear_effect": linear_effect,
                "gam_effect": gam_effect, "spline_deviation": spline_effect,
            }))
            limit = np.max(abs(grid))
            observed = x.loc[validation, feature]
            observed = observed.loc[observed.abs().le(limit)]
            local = curve_design(features, feature, observed.to_numpy())
            linear_local, gam_local, spline_local = feature_effect(lr, gam, local, feature)
            effects.append(pd.DataFrame({
                "feature": feature, "fold": fold, "n_validation": len(observed),
                "spline_absolute_sum": [np.abs(spline_local).sum()],
                "gam_minus_linear_absolute_sum": [np.abs(gam_local - linear_local).sum()],
                "plot_limit": limit, "smooth": bool(gam.smooth_mask[x.columns.get_loc(feature)]),
            }))
            probe_sample = curve_design(features, feature, sample[feature].to_numpy())
            reconstructed += np.asarray(feature_effect(lr, gam, probe_sample, feature)[:2])
        zero = sample.iloc[:1] * 0.
        np.testing.assert_allclose(reconstructed[0], lr.decision_function(sample) - lr.decision_function(zero)[0], atol=1e-12)
        np.testing.assert_allclose(
            reconstructed[1], gam.model.decision_function(gam.transform(sample)) - gam.model.decision_function(gam.transform(zero))[0],
            atol=1e-12,
        )
    effects = pd.concat(effects, ignore_index=True)
    summary = effects.groupby("feature", sort=False).agg(
        n_validation=("n_validation", "sum"), plot_limit=("plot_limit", "first"),
        smooth=("smooth", "all"), spline_absolute_sum=("spline_absolute_sum", "sum"),
        gam_minus_linear_absolute_sum=("gam_minus_linear_absolute_sum", "sum"),
    ).reset_index()
    summary["mean_absolute_spline_deviation"] = summary.pop("spline_absolute_sum") / summary["n_validation"]
    summary["mean_absolute_gam_minus_linear_effect"] = summary.pop("gam_minus_linear_absolute_sum") / summary["n_validation"]
    return pd.concat(curves, ignore_index=True), summary


def plot_curves(curves, x, destination):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
    for ax, (feature, (title, xlabel)) in zip(axes.flat, DISPLAY_FEATURES.items(), strict=True):
        feature_curves = curves.loc[curves["feature"].eq(feature)]
        grid = feature_curves.groupby("difference", sort=True).agg(
            linear=("linear_effect", "mean"), gam=("gam_effect", "mean"),
            gam_low=("gam_effect", "min"), gam_high=("gam_effect", "max"),
        )
        ax.axhline(0, color="#adb5ba", linewidth=.8)
        ax.axvline(0, color="#adb5ba", linewidth=.8)
        ax.fill_between(grid.index, grid["gam_low"], grid["gam_high"], color="#19727a", alpha=.20, label="GAM fold range")
        ax.plot(grid.index, grid["linear"], color="#59636b", linestyle="--", linewidth=1.7, label="Linear LR")
        ax.plot(grid.index, grid["gam"], color="#19727a", linewidth=2, label="GAM mean")
        if len(grid) > 3:
            observed = x[feature].to_numpy()
            counts, edges = np.histogram(np.r_[observed, -observed], bins=24, range=(grid.index.min(), grid.index.max()))
            ax.stairs(.11 * counts / counts.max(), edges, fill=True, transform=ax.get_xaxis_transform(),
                      color="#53616a", alpha=.16, linewidth=0)
        else:
            ax.set_xticks(grid.index)
        ax.set(title=title, xlabel=xlabel)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Contribution to log odds of an A win")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Learned feature effects for signed A-minus-B differences")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-run", type=Path)
    args = parser.parse_args()
    run = args.comparison_run or sorted(RESULTS.glob("*/comparison_metadata.json"))[-1].parent
    manifest = json.loads((run / "comparison_metadata.json").read_text())
    if (manifest["phase"], manifest["split"]) != (3, "train"):
        raise ValueError("Expected the frozen training-only classifier comparison.")
    source = RESULTS / manifest["setup_run"] / "frozen_p6_training_pairs.parquet"
    if input_fingerprint(source) != manifest["frozen_pairs_sha256"]:
        raise ValueError("Frozen P6 features have changed.")
    setup = json.loads((source.parent / "setup_metadata.json").read_text())
    pairs = pd.read_parquet(source)
    saved = pd.read_parquet(run / "oof_predictions.parquet")
    pd.testing.assert_frame_equal(pairs[IDENTIFIERS], saved[IDENTIFIERS])
    logistic = pd.read_csv(RESULTS / manifest["runs"]["logistic"] / "outer_folds.csv")
    logistic = logistic.loc[logistic["model"].eq("M1")].set_index("outer_fold")
    gam = pd.read_csv(RESULTS / manifest["runs"]["gam"] / "outer_folds.csv").set_index("outer_fold")
    with threadpool_limits(limits=1):
        curves, summary = compare_shapes(pairs, setup["features"], logistic, gam, saved)
    output = run / "nonlinear_effects"
    output.mkdir(exist_ok=True)
    curves.to_csv(output / "feature_effects.csv", index=False)
    summary.to_csv(output / "shape_summary.csv", index=False)
    (output / "shape_metadata.json").write_text(json.dumps({
        "phase": "4A", "split": "train", "retuned": False, "absolute_quantile": ABSOLUTE_QUANTILE,
        "grid_points": GRID_POINTS, "effect_scale": "additive log-odds contribution centered at zero gap",
        "curve_interval": "range of the three fitted outer-fold models",
        "comparison_predictions_sha256": input_fingerprint(run / "oof_predictions.parquet"),
    }, indent=2) + "\n")
    plot_curves(curves, pairs, output / "gam_feature_effects.png")
    print(summary.sort_values("mean_absolute_spline_deviation", ascending=False).round(5).to_string(index=False))
    print(f"Saved additive feature effects to {output}")


if __name__ == "__main__":
    main()
