"""Audit observed coverage, agreement, semantic zeros, and failures offline."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_full_training import FULL, PILOT, RUNS, load_protocol
from feature_aggregator import aggregate, aggregate_features, feature_arrays
from reliability_analysis import cross_model, within_model
from storage import ExtractionStore


def coverage_by_feature(replies, arrays, pairs, features):
    left = replies.get_indexer(zip(pairs["discussion_id"], pairs["winning_reply_id"]))
    right = replies.get_indexer(zip(pairs["discussion_id"], pairs["losing_reply_id"]))
    if (left < 0).any() or (right < 0).any():
        raise ValueError("The training pair manifest references an unknown reply.")
    rows = []
    for model, values in arrays.items():
        for size in range(1, values.shape[1] + 1):
            prefix = values[:, :size]
            aggregated = aggregate(prefix)
            for index, name in enumerate(features):
                raw = prefix[:, :, index]
                means = aggregated.mean[:, index]
                observed = raw[np.isfinite(raw)]
                available = np.isfinite(means)
                rows.append({
                    "model_name": model, "scheduled_runs": size, "feature": name,
                    "feature_type": features[name]["type"],
                    "planned_annotations": raw.size, "valid_annotations": len(observed),
                    "annotation_missingness": 1 - len(observed) / raw.size,
                    "observed_nonzero_prevalence": np.mean(observed != 0) if len(observed) else np.nan,
                    "observed_variance": np.var(observed, ddof=1) if len(observed) > 1 else np.nan,
                    "aggregate_reply_variance": np.var(means[available], ddof=1) if available.sum() > 1 else np.nan,
                    "replies_covered": int(available.sum()), "replies": len(replies),
                    "pairs_covered": int((available[left] & available[right]).sum()), "pairs": len(pairs),
                })
    return pd.DataFrame(rows)


def semantic_zero_frequency(runs, features):
    semantic = [name for name, spec in features.items() if spec["extraction"] == "llm"]
    records = []
    for model, frame in runs.groupby("model_name"):
        groups = [("all", frame), *[(str(k), subset) for k, subset in frame.groupby("run_number")]]
        for slot, subset in groups:
            successful = subset.loc[subset["status"].eq("success"), semantic]
            complete = successful.dropna()
            zeros = int(complete.eq(0).all(axis=1).sum())
            records.append({
                "model_name": model, "run_slot": slot, "planned_tasks": len(subset),
                "successful_tasks": len(successful), "complete_semantic_vectors": len(complete),
                "partial_semantic_vectors": len(successful) - len(complete),
                "all_zero_semantic_vectors": zeros,
                "all_zero_share_of_complete": zeros / len(complete) if len(complete) else np.nan,
            })
    return pd.DataFrame(records)


def failure_family(category, status):
    if status == "validation_failed":
        return "validation"
    if category == "truncated":
        return "output_truncation"
    if category == "moderation":
        return "moderation"
    if category in {"rate_limit", "transient_provider", "authentication", "provider_error"}:
        return "infrastructure_or_provider"
    return "unclassified_api_failure"


def failure_audit(run, runs):
    store = ExtractionStore(run / "results.sqlite3", read_only=True)
    with closing(store.connect()) as connection:
        terminal = pd.read_sql_query("""
            SELECT model_name, status,
                   json_extract(result_json, '$.error.category') AS category,
                   json_extract(result_json, '$.error.status_code') AS status_code,
                   count(*) AS count
            FROM extractions WHERE status='api_failed' GROUP BY 1,2,3,4
        """, connection)
        attempts = pd.read_sql_query("""
            SELECT e.model_name, a.status,
                   json_extract(a.attempt_json, '$.error.category') AS category,
                   json_extract(a.attempt_json, '$.error.status_code') AS status_code,
                   count(*) AS count
            FROM attempts a JOIN extractions e USING(extraction_id)
            WHERE a.status='api_failed' GROUP BY 1,2,3,4
        """, connection)
        account = dict(connection.execute("""
            SELECT count(*) AS archived_checkpoints,
                   (SELECT count(*) FROM account_blocked_attempts) AS archived_attempts
            FROM account_blocked_checkpoints
        """).fetchone())
    invalid = runs.loc[runs["status"].eq("validation_failed")].groupby("model_name").size()
    terminal = pd.concat([terminal, invalid.rename("count").reset_index().assign(
        status="validation_failed", category="validation_failed",
    )], ignore_index=True)
    for frame in (terminal, attempts):
        frame["failure_family"] = [
            failure_family(row.category, row.status) for row in frame.itertuples()
        ]
    return terminal, attempts, account


def audit(run, pilot, output):
    configs, _ = load_protocol(run / "protocol")
    features = configs["features"]["features"]
    report = json.loads((run / "analysis/coverage_report.json").read_text())
    if not report["complete"]:
        raise ValueError("A complete run export is required.")
    runs = pd.read_parquet(run / "analysis/run_features.parquet")
    if runs.loc[runs["status"].ne("success"), list(features)].notna().any().any():
        raise ValueError("Failed extractions contain observed feature values.")
    pairs = pd.read_parquet(run / "prepared/pair_manifest.parquet")
    arrays = {}
    for model, repeats in RUNS.items():
        replies, values = feature_arrays(runs, list(features), [model], repeats)
        arrays.update(values)
    feature_coverage = coverage_by_feature(replies, arrays, pairs, features)
    agreement, prevalence, _ = within_model(replies, arrays, features)
    agreement = agreement.assign(scope="full_training")
    if agreement.loc[agreement["model_name"].eq("gpt"), "comparable"].ne(0).any():
        raise ValueError("A single GPT slot cannot establish repeat agreement.")
    pilot_repeats = pd.read_parquet(pilot / "analysis/feature_reliability.parquet")
    pilot_gpt = pilot_repeats.loc[pilot_repeats["model_name"].eq("gpt")].assign(scope="reliability_pilot")
    repeated = pd.concat([agreement, pilot_gpt], ignore_index=True)
    aggregates, _ = aggregate_features(replies, arrays, features)
    between = cross_model(aggregates, ["gpt", "gemini"], features)
    between["disagreement_rate"] = 1 - between["exact_agreement"]
    all_zero = semantic_zero_frequency(runs, features)
    terminal, attempts, account = failure_audit(run, runs)

    output.mkdir(parents=True, exist_ok=True)
    frames = {
        "feature_coverage_and_variance": feature_coverage, "repeated_run_agreement": repeated,
        "feature_prevalence": prevalence, "cross_model_disagreement": between,
        "all_zero_semantic_annotations": all_zero, "terminal_failure_audit": terminal,
        "api_attempt_failure_audit": attempts,
    }
    for name, frame in frames.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    (output / "archived_account_failure_counts.json").write_text(json.dumps(account, indent=2) + "\n")

    lines = [
        "# Full-training feature audit", "",
        f"{len(pairs):,} matched pairs, {len(replies):,} unique replies, and {len(runs):,} scheduled annotations.",
        "Coverage and prevalence use observed values and count valid zeros. Semantic all-zero frequency "
        "requires every LLM-coded feature to be observed in a successful run.", "",
        "Gemini repeat agreement uses unordered run pairs within each reply. GPT has one scheduled run "
        "per full-training reply. Its repeat agreement is available as a separately labeled pilot estimate.",
        "Cross-model agreement compares binary majorities and count or ordinal means on replies with both "
        "values. Tied binary majorities are excluded from that comparison. Binary detection-frequency "
        "differences use both model means when available.", "",
        "| Model | Successful runs | Fully observed semantic vectors | All-zero semantic vectors |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in all_zero.loc[all_zero["run_slot"].eq("all")].itertuples():
        lines.append(
            f"| {row.model_name} | {row.successful_tasks:,} | {row.complete_semantic_vectors:,} | "
            f"{row.all_zero_semantic_vectors:,} ({row.all_zero_share_of_complete:.2%}) |"
        )
    lines.extend(["", "## Final slot failures", "",
                  "| Model | Failure family | Slots |", "| --- | --- | ---: |"])
    for (model, family), count in terminal.groupby(["model_name", "failure_family"])["count"].sum().items():
        lines.append(f"| {model} | {family.replace('_', ' ')} | {count:,} |")
    lines.extend([
        "",
        f"The infrastructure archive separately preserves {account['archived_checkpoints']:,} key-limit "
        f"checkpoints and {account['archived_attempts']:,} associated attempt records. Requeued attempts "
        "are excluded from the final slot-failure counts.", "",
    ])
    (output / "feature_audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit(args.run, args.pilot, args.output or args.run / "predictive/audit")
