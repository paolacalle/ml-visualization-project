"""Prepare reply-level features and cohort eligibility for pilot predictive evaluation."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT / "src"))

from config_loader import load_configs
from dataset_loader import ASSIGNMENT_COLUMNS, DEFAULT_PAIRS, MANIFEST_COLUMNS
from feature_aggregator import REPLY_KEY, aggregate_features, feature_arrays

PILOT = EXPERIMENT / "data/results/pilot"
MODELS = ("gpt", "gemini")
REPRESENTATIONS = ("gpt", "gemini", "concatenated", "averaged")


def match_training_assignments(pairs, training):
    """Keep the baseline's original A/B assignments and fold for each pilot pair."""
    if not pairs["pair_id"].is_unique or not training["pair_id"].is_unique:
        raise ValueError("Pair identifiers must be unique.")
    columns = [*ASSIGNMENT_COLUMNS, "fold"]
    assignments = training.set_index("pair_id").loc[pairs["pair_id"], columns[1:]].reset_index()
    outcome = assignments["a_wins"]
    if not outcome.isin([0, 1]).all() or assignments["fold"].isna().any():
        raise ValueError("The training assignments contain an invalid label or missing fold.")
    oriented = pd.DataFrame({
        "pair_id": assignments["pair_id"],
        "discussion_id": assignments["post_id"],
        "winning_reply_id": assignments["a_comment_id"].where(outcome.eq(1), assignments["b_comment_id"]),
        "losing_reply_id": assignments["b_comment_id"].where(outcome.eq(1), assignments["a_comment_id"]),
    })
    pd.testing.assert_frame_equal(
        pairs[MANIFEST_COLUMNS].reset_index(drop=True), oriented, check_dtype=False,
    )
    if assignments.groupby("post_id")["fold"].nunique().gt(1).any():
        raise ValueError("Baseline assignments put a discussion in multiple folds.")
    return assignments


def feature_support(aggregated, matrices):
    """Record source-model counts and the minimum support of each exported feature."""
    counts = {
        model: aggregated.loc[aggregated["model_name"].eq(model)].pivot(
            index=REPLY_KEY, columns="feature", values="valid_runs",
        ).reindex(index=matrices[model].index, columns=matrices[model].columns)
        for model in MODELS
    }
    concatenated = pd.concat([counts[model].add_prefix(f"{model}__") for model in MODELS], axis=1)
    effective = {
        **counts,
        "concatenated": concatenated,
        "averaged": counts["gpt"].where(counts["gpt"] <= counts["gemini"], counts["gemini"]),
    }
    records = []
    for label, minimums in effective.items():
        pd.testing.assert_frame_equal(
            minimums.eq(0), matrices[label].isna(), check_names=False,
        )
        for feature in minimums:
            sources = MODELS
            source_feature = feature
            if label in MODELS:
                sources = (label,)
            elif label == "concatenated":
                model, source_feature = feature.split("__", maxsplit=1)
                sources = (model,)
            records.append(minimums.index.to_frame(index=False).assign(
                representation=label, feature=feature,
                minimum_valid_runs=minimums[feature].to_numpy(),
                is_missing=minimums[feature].eq(0).to_numpy(),
                **{
                    f"{model}_valid_runs": counts[model][source_feature].to_numpy()
                    if model in sources else pd.NA for model in MODELS
                },
            ))
    support = pd.concat(records, ignore_index=True)
    support[[f"{model}_valid_runs" for model in MODELS]] = support[
        [f"{model}_valid_runs" for model in MODELS]
    ].astype("Int64")
    return effective, support


def build_pair_coverage(assignments, effective, repeats):
    pair_coverage = assignments[["pair_id", "post_id", "fold"]].rename(columns={"post_id": "discussion_id"})
    for representation, counts in effective.items():
        sides = []
        reply_minimum = counts.min(axis=1)
        for side in ("a", "b"):
            index = pd.MultiIndex.from_arrays([assignments["post_id"], assignments[f"{side}_comment_id"]])
            support = reply_minimum.reindex(index)
            if support.isna().any():
                raise ValueError(f"Missing a planned reply in the {representation} feature matrix.")
            sides.append(support.to_numpy())
        pair_coverage[f"{representation}_min_valid_runs"] = np.minimum(*sides)
    pair_coverage["common_min_valid_runs"] = pair_coverage[
        [f"{name}_min_valid_runs" for name in REPRESENTATIONS]
    ].min(axis=1)
    pair_coverage["missing_representations"] = [
        [name for name, value in zip(REPRESENTATIONS, row) if value == 0]
        for row in pair_coverage[[f"{name}_min_valid_runs" for name in REPRESENTATIONS]].to_numpy()
    ]

    rows = []
    for threshold in range(1, repeats + 1):
        for representation in (*REPRESENTATIONS, "common"):
            eligible = pair_coverage.loc[pair_coverage[f"{representation}_min_valid_runs"].ge(threshold)]
            rows.append({
                "min_valid_runs": threshold, "representation": representation,
                "eligible_pairs": len(eligible), "excluded_pairs": len(assignments) - len(eligible),
                "eligible_discussions": eligible["discussion_id"].nunique(),
                "baseline_folds_represented": eligible["fold"].nunique(),
            })
    return pair_coverage, pd.DataFrame(rows)


def coverage_report(assignments, pair_coverage, coverage, threshold):
    table = coverage.pivot(index="min_valid_runs", columns="representation", values="eligible_pairs")
    selected = pair_coverage.loc[pair_coverage["common_min_valid_runs"].ge(threshold)]
    folds = ", ".join(f"fold {fold} has {count}" for fold, count in selected["fold"].value_counts().sort_index().items())
    run_label = "run" if threshold == 1 else "runs"
    lines = [
        "# Pilot predictive dataset coverage", "",
        f"The pilot contains {len(assignments)} training pairs. The initial cohort has **{len(selected)} pairs** "
        f"across {selected['discussion_id'].nunique()} discussions at a minimum of {threshold} valid "
        f"{run_label} per feature, per reply, and per contributing model.", "",
        "The GPT and Gemini features are means of valid runs. Concatenated features retain each model's means. "
        "Averaged features give each model equal weight and require both means. A valid zero counts as an "
        "observation. A missing feature has zero support and stays missing.", "",
        "## Eligible matched pairs by minimum support", "",
        "| Valid runs required | GPT | Gemini | Concatenated | Averaged | Common cohort |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for minimum, row in table.iterrows():
        counts = " | ".join(str(row[name]) for name in (*REPRESENTATIONS, "common"))
        lines.append(f"| {minimum} | {counts} |")
    lines.extend([
        "", f"At the selected threshold, {len(assignments) - len(selected)} pairs fall short in at least one "
        "representation. The pair coverage table records each pair's lowest feature support by representation.",
        "", f"Baseline fold coverage in the initial cohort is {folds or 'empty'}.",
        "", "Reply-level matrices contain identifiers and features. The pair assignments retain the baseline "
        "labels and folds for constructing differences in the next step.", "",
    ])
    return "\n".join(lines)


def prepare(pilot, training_pairs, output, min_valid_runs):
    configs = load_configs(pilot / "protocol/config")
    phase = configs["experiment"]["phases"]["pilot"]
    features = configs["features"]["features"]
    repeats = phase["runs_per_model"]
    if not 1 <= min_valid_runs <= repeats:
        raise ValueError(f"Minimum valid runs must be between 1 and {repeats}.")
    metadata = json.loads((pilot / "prepared/preparation_metadata.json").read_text())
    if metadata["phase"] != "pilot" or metadata["split"] != "train":
        raise ValueError("Predictive preparation requires a training pilot.")
    pairs = pd.read_parquet(pilot / "prepared/pair_manifest.parquet")
    if len(pairs) != phase["sample_pairs"]:
        raise ValueError("Pair count differs from the frozen pilot configuration.")
    assignments = match_training_assignments(pairs, pd.read_parquet(training_pairs))
    runs = pd.read_parquet(pilot / "analysis/run_features.parquet")
    task_keys = [*REPLY_KEY, "model_name", "run_number"]
    planned = pd.read_parquet(pilot / "task_manifest.parquet", columns=task_keys)
    pd.testing.assert_frame_equal(
        runs[task_keys].sort_values(task_keys, ignore_index=True),
        planned.sort_values(task_keys, ignore_index=True),
        check_dtype=False,
    )
    if not runs["status"].isin(["success", "api_failed", "validation_failed"]).all():
        raise ValueError("The predictive dataset requires terminal checkpoints for all pilot tasks.")
    if runs.loc[runs["status"].ne("success"), list(features)].notna().any().any():
        raise ValueError("A failed checkpoint contains a nonmissing feature value.")
    if set(runs["model_name"]) != set(MODELS):
        raise ValueError("The predictive pilot requires GPT and Gemini.")
    replies, arrays = feature_arrays(runs, list(features), MODELS, repeats)
    aggregated, matrices = aggregate_features(replies, arrays, features)
    effective, support = feature_support(aggregated, matrices)
    pair_coverage, coverage = build_pair_coverage(assignments, effective, repeats)
    eligible = pair_coverage.loc[pair_coverage["common_min_valid_runs"].ge(min_valid_runs), "pair_id"]

    frames = {
        **{f"features_{name}": matrix.reset_index() for name, matrix in matrices.items()},
        "feature_support": support,
        "pair_assignments": assignments,
        "pair_coverage": pair_coverage,
        "coverage_by_min_valid_runs": coverage,
        "eligible_pairs": assignments.loc[assignments["pair_id"].isin(eligible)],
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary)
        for name, frame in frames.items():
            frame.to_parquet(staged / f"{name}.parquet", index=False)
        (staged / "coverage_report.md").write_text(
            coverage_report(assignments, pair_coverage, coverage, min_valid_runs), encoding="utf-8",
        )
        for path in staged.iterdir():
            path.replace(output / path.name)
    return len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--training-pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-valid-runs", type=int, default=1)
    args = parser.parse_args()
    output = args.output or args.pilot / "predictive/prepared"
    count = prepare(args.pilot, args.training_pairs, output, args.min_valid_runs)
    print(f"Prepared {count} eligible matched pairs in {output}")


if __name__ == "__main__":
    main()
