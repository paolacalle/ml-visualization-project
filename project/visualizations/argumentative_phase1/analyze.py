"""Build Phase 1 features and discussion-clustered comparisons from saved annotations."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import t

from sources import (ARCHIVE, COHORTS, REPLY_KEY, RUN_KEY, diagnostic_inventory,
                     pair_metadata, read_annotations, taxonomy)


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    group: str
    share_of: str | None = None
    rate_by: str | None = None


DIRECTIONS = {("reply", "op"): "reply_to_op", ("reply", "reply"): "reply_to_reply",
              ("op", "op"): "op_to_op"}


def catalog(roles, types):
    return [
        Feature("reply_components", "Reply components", "Component total", rate_by="reply_word_count"),
        *[Feature(f"component_{role}", role.title(), "Component", "reply_components", "reply_word_count")
          for role in roles],
        Feature("graph_edges", "All relationships", "Graph total", rate_by="graph_opportunities"),
        *[Feature(f"graph_{kind}", kind.title(), "Graph relationship", "graph_edges", "graph_opportunities")
          for kind in types],
        Feature("reply_edges", "Reply relationships", "Reply total", rate_by="reply_word_count"),
        *[Feature(f"reply_{kind}", kind.title(), "Reply relationship", "reply_edges", "reply_word_count")
          for kind in types],
        Feature("reply_to_op", "Reply to OP", "Direction", "graph_edges", "reply_word_count"),
        Feature("reply_to_reply", "Reply to reply", "Direction", "graph_edges", "reply_word_count"),
        Feature("op_to_op", "OP to OP", "Direction", "graph_edges", "op_opportunities"),
        Feature("graph_explicit", "Explicit", "Graph grounding", "graph_edges", "graph_opportunities"),
        Feature("graph_inferred", "Inferred", "Graph grounding", "graph_edges", "graph_opportunities"),
        Feature("reply_explicit", "Reply explicit", "Reply grounding", "reply_edges", "reply_word_count"),
        Feature("reply_inferred", "Reply inferred", "Reply grounding", "reply_edges", "reply_word_count"),
    ]


def graph_counts(nodes, edges, roles, types, definitions):
    source_by_id = {}
    role_counts = Counter()
    for node in nodes:
        source, key = node["source"], node["local_id"]
        node_roles = node["roles"]
        if (source not in {"reply", "op"} or key in source_by_id or
                not node_roles or not set(node_roles) <= set(roles)):
            raise ValueError(f"Unexpected archived node source or roles for {key}.")
        source_by_id[key] = source
        if source == "reply":
            role_counts.update(f"component_{role}" for role in set(node_roles))
    counts = Counter(role_counts)
    source_counts = Counter(source_by_id.values())
    seen = set()
    for edge in edges:
        direction = (source_by_id[edge["source"]], source_by_id[edge["target"]])
        kind = edge["type"]
        identity = (edge["source"], edge["target"], kind)
        if (kind not in types or direction not in DIRECTIONS or type(edge["inferred"]) is not bool
                or identity in seen or edge["source"] == edge["target"]):
            raise ValueError("Unexpected archived edge type, direction, or inference flag.")
        seen.add(identity)
        flag = "inferred" if edge["inferred"] else "explicit"
        counts[DIRECTIONS[direction]] += 1
        counts[f"graph_{kind}"] += 1
        counts[f"graph_{flag}"] += 1
        if direction[0] == "reply":
            counts["reply_edges"] += 1
            counts[f"reply_{kind}"] += 1
            counts[f"reply_{flag}"] += 1
    op, reply = source_counts["op"], source_counts["reply"]
    counts["reply_components"] = reply
    counts["graph_edges"] = len(edges)
    return {
        **{definition.key: counts[definition.key] for definition in definitions},
        "op_components": op,
        "op_opportunities": op * (op - 1),
        "graph_opportunities": op * (op - 1) + reply * (reply - 1) + reply * op,
    }


def expand_measures(frame, definitions):
    columns = {}
    for feature in definitions:
        count = frame[feature.key].astype("Int64")
        columns[feature.key] = count
        columns[f"{feature.key}__presence"] = count.gt(0)
        if feature.rate_by:
            denominator = frame[feature.rate_by]
            columns[f"{feature.key}__rate"] = 100 * count / denominator.where(denominator.gt(0))
        if feature.share_of:
            denominator = frame[feature.share_of]
            columns[f"{feature.key}__share"] = count / denominator.where(denominator.gt(0))
    return pd.concat([frame.drop(columns=[feature.key for feature in definitions]),
                      pd.DataFrame(columns, index=frame.index)], axis=1)


def cluster_interval(estimate, influence, clusters, groups):
    if groups < 2:
        return np.nan, np.nan, np.nan
    total = np.bincount(clusters, weights=influence, minlength=groups)
    se = np.sqrt(groups / (groups - 1) * np.dot(total, total))
    if np.isclose(se, 0, atol=1e-14):
        return estimate, estimate, 1.0 if np.isclose(estimate, 0, atol=1e-14) else np.nan
    half_width = t.ppf(0.975, groups - 1) * se
    return estimate - half_width, estimate + half_width, 2 * t.sf(abs(estimate / se), groups - 1)


def contrast(values, outcome, discussions, standardized=False, percent=False):
    """Group means, difference, and a small-sample corrected cluster sandwich."""
    winning = values[outcome]
    comparison = values[~outcome]
    report = {
        "n_delta": len(winning), "n_comparison": len(comparison),
        "n_discussions": len(set(discussions)),
        "delta_mean": np.mean(winning) if len(winning) else np.nan,
        "comparison_mean": np.mean(comparison) if len(comparison) else np.nan,
        "delta_median": np.median(winning) if len(winning) else np.nan,
        "comparison_median": np.median(comparison) if len(comparison) else np.nan,
    }
    if not len(winning) or not len(comparison):
        return report
    scale = 100 if percent else 1
    estimate = (report["delta_mean"] - report["comparison_mean"]) * scale
    counts = np.where(outcome, len(winning), len(comparison))
    residuals = values - np.where(outcome, report["delta_mean"], report["comparison_mean"])
    influence = np.where(outcome, 1, -1) * residuals / counts * scale
    clusters, discussion_keys = pd.factorize(discussions)
    groups = len(discussion_keys)
    low, high, p = cluster_interval(estimate, influence, clusters, groups)
    report.update(difference=estimate, ci_low=low, ci_high=high, p_value=p)
    if standardized:
        # Equal weight for the two within-outcome variances, using population moments.
        variances = np.array([np.var(comparison), np.var(winning)])
        pooled_sd = np.sqrt(variances.mean())
        if pooled_sd > 0:
            effect = estimate / pooled_sd
            variance_influence = (residuals**2 - variances[outcome.astype(int)]) / (2 * counts)
            effect_influence = (
                influence / pooled_sd - estimate / (2 * pooled_sd**3) * variance_influence
            )
            s_low, s_high, _ = cluster_interval(effect, effect_influence, clusters, groups)
            report.update(standardized_difference=effect, standardized_ci_low=s_low,
                          standardized_ci_high=s_high)
    return report


def measures(feature):
    yield "count", feature.key, "count"
    yield "presence", f"{feature.key}__presence", "percentage points"
    if feature.rate_by:
        unit = ("per 100 reply words" if feature.rate_by == "reply_word_count"
                else "per 100 eligible directed node pairs")
        yield "rate", f"{feature.key}__rate", unit
    if feature.share_of:
        yield "share", f"{feature.key}__share", "percentage points of composition"


def outcome_arrays(sample):
    return sample["delta_winning_branch"].to_numpy(dtype=bool), sample["discussion_id"].to_numpy()


def benjamini_hochberg(table, family):
    table["p_adjusted_bh"] = np.nan
    for _, sample in table.dropna(subset="p_value").groupby(family):
        ordered = sample["p_value"].sort_values()
        q_values = ordered.to_numpy() * len(ordered) / np.arange(1, len(ordered) + 1)
        table.loc[ordered.index, "p_adjusted_bh"] = np.minimum.accumulate(q_values[::-1])[::-1].clip(0, 1)
    return table


def within_runs(frame, definitions):
    rows = []
    for key, run in frame.groupby(["cohort", *RUN_KEY]):
        for feature in definitions:
            for metric, column, unit in measures(feature):
                sample = run.loc[run[column].notna()]
                values = sample[column].to_numpy(dtype=float)
                outcome, discussions = outcome_arrays(sample)
                percent = metric in {"presence", "share"}
                stats = contrast(values, outcome, discussions, standardized=metric in {"count", "rate"},
                                 percent=percent)
                if metric == "presence":
                    stats["absolute_prevalence_difference_pp"] = abs(stats.get("difference", np.nan))
                rows.append(dict(cohort=key[0], model_name=key[1], run_number=key[2],
                                 feature=feature.key, label=feature.label, group=feature.group,
                                 metric=metric, difference_unit=unit, **stats))
    return benjamini_hochberg(pd.DataFrame(rows), ["cohort", *RUN_KEY])


def cross_runs(frame, definitions):
    rows = []
    valid = frame.loc[frame["annotation_complete"]]
    for cohort, cohort_data in valid.groupby("cohort"):
        blocks = {key: block for key, block in cohort_data.groupby(RUN_KEY)}
        for (left, left_run), (right, right_run) in combinations(blocks, 2):
            if left == right or (cohort == "pilot" and left_run != right_run):
                continue
            left_rows, right_rows = blocks[left, left_run], blocks[right, right_run]
            paired = left_rows.merge(right_rows.drop(columns="delta_winning_branch"), on=REPLY_KEY,
                                     validate="one_to_one", suffixes=("_left", "_right"))
            for feature in definitions:
                for metric, column, unit in measures(feature):
                    observed = [f"{column}_left", f"{column}_right"]
                    sample = paired.dropna(subset=observed)
                    first, second = sample[observed].to_numpy(dtype=float).T
                    outcome, discussions = outcome_arrays(sample)
                    percent = metric in {"presence", "share"}
                    a = contrast(first, outcome, discussions, percent=percent)
                    b = contrast(second, outcome, discussions, percent=percent)
                    gap = contrast(first - second, outcome, discussions, percent=percent)
                    scale = 100 if percent else 1
                    delta_a, delta_b = a.get("difference", np.nan), b.get("difference", np.nan)
                    direction = "insufficient"
                    if np.isfinite(delta_a) and np.isfinite(delta_b):
                        threshold = 2 if metric == "presence" else 1 if metric == "share" else None
                        if threshold is not None and max(abs(delta_a), abs(delta_b)) < threshold:
                            direction = "small in both"
                        elif threshold is not None and min(abs(delta_a), abs(delta_b)) < threshold:
                            direction = "larger in one"
                        elif np.sign(delta_a) * np.sign(delta_b) > 0:
                            direction = "same direction"
                        elif np.sign(delta_a) * np.sign(delta_b) < 0:
                            direction = "opposite directions"
                        else:
                            direction = "at least one zero"
                    row = dict(
                        cohort=cohort, model_left=left, run_left=left_run,
                        model_right=right, run_right=right_run, feature=feature.key,
                        label=feature.label, group=feature.group, metric=metric, difference_unit=unit,
                        shared_valid_graphs=len(paired), direction=direction, **gap,
                    )
                    for side, stats, values in (("left", a, first), ("right", b, second)):
                        row.update({f"{side}_{key}": stats.get(key, np.nan) for key in (
                            "delta_mean", "comparison_mean", "difference", "ci_low", "ci_high",
                        )})
                        row[f"{side}_overall_mean"] = np.mean(values) if len(values) else np.nan
                    row["overall_mean_gap"] = (row["left_overall_mean"] - row["right_overall_mean"]) * scale
                    if metric == "presence":
                        either = np.count_nonzero((first > 0) | (second > 0))
                        row["both_present"] = int(np.count_nonzero((first > 0) & (second > 0)))
                        row["neither_present"] = int(np.count_nonzero((first == 0) & (second == 0)))
                        row["left_only_present"] = int(np.count_nonzero((first > 0) & (second == 0)))
                        row["right_only_present"] = int(np.count_nonzero((second > 0) & (first == 0)))
                        row["positive_jaccard"] = row["both_present"] / either if either else np.nan
                    rows.append(row)
    return benjamini_hochberg(pd.DataFrame(rows), [
        "cohort", "model_left", "run_left", "model_right", "run_right",
    ])


def coverage(frame):
    columns = ["cohort", *RUN_KEY, "delta_winning_branch", "status", "annotation_complete"]
    run_counts = frame.groupby(columns, as_index=False).size().rename(columns={"size": "replies"})
    model_counts, overlap = [], []
    for cohort, block in frame.groupby("cohort"):
        for outcome, group in block.groupby("delta_winning_branch"):
            models = {}
            for model, runs in group.groupby("model_name"):
                valid = runs.loc[runs["annotation_complete"]]
                models[model] = set(valid[REPLY_KEY].itertuples(index=False, name=None))
                model_counts.append((cohort, model, outcome, len(models[model]),
                                     len(runs[REPLY_KEY].drop_duplicates()), runs["run_number"].nunique()))
            for left, right in combinations(sorted(models), 2):
                overlap.append((cohort, outcome, left, right, len(models[left] & models[right]),
                                len(models[left] - models[right]), len(models[right] - models[left])))
    return (
        run_counts,
        pd.DataFrame(model_counts, columns=[
            "cohort", "model_name", "delta_winning_branch", "any_valid_replies", "scheduled_replies", "runs",
        ]),
        pd.DataFrame(overlap, columns=[
            "cohort", "delta_winning_branch", "model_left", "model_right", "both_valid", "left_only", "right_only",
        ]),
    )


def example_index(frame, definitions):
    identifiers = ["cohort", *RUN_KEY, *REPLY_KEY, "extraction_id", "delta_winning_branch"]
    valid = frame.loc[frame["annotation_complete"]]
    columns = [f"{feature.key}__presence" for feature in definitions]
    return valid[identifiers + columns].rename(
        columns={column: column.removesuffix("__presence") for column in columns}
    ).melt(id_vars=identifiers, var_name="feature", value_name="present")


def build(output):
    roles, types = taxonomy(ARCHIVE / "full_training")
    definitions = catalog(roles, types)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    feature_sets, link_sets, issue_sets = [], [], []
    for cohort in COHORTS:
        if taxonomy(ARCHIVE / cohort) != (roles, types):
            raise ValueError(f"The archived graph taxonomy differs in {cohort}.")
        print(f"Reading {cohort} annotations", flush=True)
        replies, links = pair_metadata(cohort)
        annotations, issues = read_annotations(
            cohort, lambda nodes, edges: graph_counts(nodes, edges, roles, types, definitions)
        )
        annotations = annotations.merge(replies, on=REPLY_KEY, how="left", validate="many_to_one")
        if annotations["delta_winning_branch"].isna().any():
            raise ValueError(f"Annotation tasks lack known reply outcomes in {cohort}.")
        feature_sets.append(annotations.assign(cohort=cohort))
        link_sets.append(links.assign(cohort=cohort))
        issue_sets.append(issues.assign(cohort=cohort))
    frame = expand_measures(pd.concat(feature_sets, ignore_index=True), definitions)
    run_counts, model_counts, model_overlap = coverage(frame)
    diagnostic_runs, diagnostic_overlap = diagnostic_inventory(frame.loc[
        frame["cohort"].eq("full_training"), REPLY_KEY + ["delta_winning_branch"],
    ].drop_duplicates())
    print("Estimating within-run and shared-reply effects", flush=True)
    comparisons = within_runs(frame, definitions)
    cross = cross_runs(frame, definitions)
    outputs = {
        "features": frame, "example_feature_index": example_index(frame, definitions),
        "example_pair_links": pd.concat(link_sets, ignore_index=True),
    }
    for name, table in outputs.items():
        table.to_parquet(tables / f"{name}.parquet", index=False, compression="zstd")
    for name, table in {
        "feature_comparisons": comparisons, "cross_annotator_comparisons": cross,
        "run_coverage": run_counts, "model_coverage": model_counts, "model_overlap": model_overlap,
        "validation_issues": pd.concat(issue_sets, ignore_index=True),
        "diagnostic_inventory": diagnostic_runs, "diagnostic_overlap": diagnostic_overlap,
    }.items():
        table.to_csv(tables / f"{name}.csv", index=False, float_format="%.8g")
    (tables / "feature_catalog.json").write_text(
        json.dumps([vars(feature) for feature in definitions], indent=2) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--figures-only", action="store_true", help="Render figures from the existing tables.")
    args = parser.parse_args()
    if not args.figures_only:
        build(args.output)
    with tempfile.TemporaryDirectory(prefix="argumentative-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        from figures import render
        render(args.output)


if __name__ == "__main__":
    main()
