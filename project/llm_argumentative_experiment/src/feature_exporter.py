"""Export reliability, stability, and modeling features from saved pilot results."""

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd

from config_loader import load_configs
from dataset_loader import prepare_dataset
from extractor import build_extraction_id
from feature_aggregator import aggregate_features, feature_arrays
from prompt_builder import build_user_prompt, prompt_hash
from reliability_analysis import cross_model, within_model
from stability_analysis import analyze_stability, pooled_stability
from storage import ExtractionStore
from task_manifest import artifact_hashes, load_task_manifest

DEFAULT_PILOT = Path(__file__).resolve().parents[1] / "data/results/pilot"
TOLERANCES = {
    "binary_mean_absolute_change": 0.05,
    "majority_flip_rate": 0.05,
    "ranking_flip_rate": 0.10,
}
COVERAGE_GAP = 0.01


def read_protocol(pilot):
    root = pilot / "protocol"
    configs = load_configs(root / "config")
    artifacts = {
        "system_prompt": (root / "prompts/system_v3.txt").read_text(),
        "schema": json.loads((root / "schemas/extraction_v3.json").read_text()),
    }
    return configs, artifacts


def _valid_values(result, features):
    values = {name: None for name in features}
    if result["status"] != "success":
        return values
    vector = result["feature_vector"]
    if set(vector) != set(features):
        raise ValueError(f"Feature definitions differ from {result['extraction_id']}.")
    for name, definition in features.items():
        value = vector[name]
        if value is None:
            continue
        kind = definition["type"]
        valid = type(value) is int and value >= 0
        if kind == "binary":
            valid = valid and value <= 1
        elif kind == "ordinal":
            valid = valid and value in definition["scoring_rubric"]
        if not valid:
            raise ValueError(f"Invalid saved value for {name}: {value!r}")
        values[name] = value
    return values


def _is_zero(values):
    return bool(values) and all(value == 0 for value in values)


def run_features(database, tasks, configs, artifacts):
    """Join checkpoints to the exact planned IDs and represent unfinished slots explicitly."""
    hashes = artifact_hashes(configs, **artifacts)
    features = configs["features"]["features"]
    stored = {}
    if database.is_file():
        with closing(ExtractionStore(database, read_only=True).connect()) as connection:
            rows = connection.execute("SELECT extraction_id, result_json FROM extractions")
            stored = {key: json.loads(payload) for key, payload in rows}
    rows = []
    for task in tasks:
        item = task.extraction_input
        key = build_extraction_id(
            item, task.phase, task.model_name, task.run_number, hashes["config_hash"],
            hashes["system_prompt_hash"], prompt_hash(build_user_prompt(item.op_text, item.reply_text)),
            hashes["schema_hash"],
        )
        result = stored.pop(key, {"status": "pending", "attempts": []})
        attempts = result["attempts"]
        costs = [
            ((attempt["response"] or {}).get("usage") or {}).get("cost")
            for attempt in attempts
        ]
        known = [cost for cost in costs if cost is not None]
        warnings = (result.get("validation_report") or {}).get("warnings", [])
        vector = _valid_values(result, features)
        response = result.get("response") or {}
        rows.append({
            "discussion_id": item.discussion_id, "reply_id": item.reply_id,
            "model_name": task.model_name, "run_number": task.run_number, "extraction_id": key,
            "status": result["status"], "provider": response.get("provider"),
            "returned_model": response.get("returned_model"),
            "attempts": len(attempts), "validation_repairs": sum(
                attempt.get("request_kind") == "validation_repair" for attempt in attempts
            ),
            "truncations": sum(
                (attempt["response"] or {}).get("finish_reason") == "length" for attempt in attempts
            ),
            "api_errors": sum(attempt["status"] == "api_failed" for attempt in attempts),
            "reported_usd": sum(known) if known else None, "unpriced_attempts": len(costs) - len(known),
            "request_elapsed_seconds": sum(attempt.get("elapsed_seconds") or 0 for attempt in attempts),
            "all_zero_vector": _is_zero(list(vector.values())),
            "all_zero_llm_features": _is_zero([
                value for name, value in vector.items() if features[name]["extraction"] == "llm"
            ]),
            "warning_codes": sorted({warning["code"] for warning in warnings}),
            **vector,
        })
    if stored:
        raise ValueError(f"{len(stored)} saved extractions are outside the frozen manifest.")
    frame = pd.DataFrame(rows)
    frame[list(features)] = frame[list(features)].astype("Int64")
    return frame


def _pair_coverage(matrix, pairs):
    def select(side):
        index = pd.MultiIndex.from_frame(
            pairs[["discussion_id", f"{side}_reply_id"]].rename(columns={f"{side}_reply_id": "reply_id"})
        )
        return matrix.reindex(index).notna().to_numpy()

    valid = select("winning") & select("losing")
    return {
        "pairs": len(pairs),
        "pairs_with_complete_vectors": int(valid.all(axis=1).sum()),
        "pairs_with_a_shared_feature": int(valid.any(axis=1).sum()),
        "valid_pair_feature_slots": int(valid.sum()),
        "planned_pair_feature_slots": valid.size,
    }


def coverage_report(runs, matrices, pairs):
    coverage = {}
    for model, matrix in matrices.items():
        available = matrix.notna()
        coverage[model] = {
            "replies": len(matrix), "replies_with_a_feature": int(available.any(axis=1).sum()),
            "replies_with_complete_vectors": int(available.all(axis=1).sum()),
            **_pair_coverage(matrix, pairs),
        }
    execution = {}
    for name, frame in runs.groupby("model_name", sort=False):
        execution[name] = {
            "tasks": dict(Counter(frame["status"])),
            "attempts": int(frame["attempts"].sum()),
            "reported_usd": float(frame["reported_usd"].sum()),
            "unpriced_attempts": int(frame["unpriced_attempts"].sum()),
            "truncations": int(frame["truncations"].sum()),
            "api_errors": int(frame["api_errors"].sum()),
            "validation_repairs": int(frame["validation_repairs"].sum()),
            "all_zero_vector": int(frame["all_zero_vector"].sum()),
            "all_zero_llm_features": int(frame["all_zero_llm_features"].sum()),
            "returned_routes": [
                {"provider": provider, "returned_model": model, "checkpoints": count}
                for (provider, model), count in frame.groupby(["provider", "returned_model"]).size().items()
            ],
        }
    return {"representations": coverage, "execution": execution}


def recommend(pooled, runs, *, full_inputs, complete):
    """Select the smallest passing repeat count and project the training cost."""
    recommendations = {}
    for name, model in pooled.groupby("model_name"):
        final = model.iloc[-1]
        coverage_gap = final["complete_pair_coverage"] - model["complete_pair_coverage"]
        acceptable = model[list(TOLERANCES)].le(pd.Series(TOLERANCES)).all(axis=1)
        eligible = model.loc[acceptable & (coverage_gap <= COVERAGE_GAP + 1e-12)]
        below_reference = eligible.loc[eligible["run_count"] < final["run_count"]]
        if not complete or eligible.empty:
            recommendations[name] = {"runs": None, "plateau_below_seven": False}
            continue
        count = int(eligible["run_count"].min())
        checkpoints = runs.loc[runs["model_name"] == name]
        billed = checkpoints["reported_usd"].sum()
        unpriced = checkpoints["unpriced_attempts"].sum()
        projected_tasks = full_inputs * count
        recommendations[name] = {
            "runs": count, "plateau_below_seven": not below_reference.empty,
            "full_tasks": projected_tasks,
            "estimated_reported_usd": float(projected_tasks * billed / len(checkpoints)),
            "estimated_accounted_usd": float(projected_tasks * (billed + 0.005 * unpriced) / len(checkpoints)),
            "ideal_request_hours_at_13_workers": float(
                projected_tasks * checkpoints["request_elapsed_seconds"].mean() / 3600 / 13
            ),
        }
    return {
        "sample_complete": complete, "full_unique_training_inputs": full_inputs,
        "tolerances": TOLERANCES, "maximum_complete_pair_coverage_gap": COVERAGE_GAP,
        "models": recommendations,
    }


def _feature_flags(stability, matched, decision):
    frame = stability.merge(matched, on=["model_name", "run_count", "feature", "feature_type"])
    by_model = []
    for model, settings in decision["models"].items():
        if settings["runs"] is None:
            continue
        selected = frame.loc[
            (frame["model_name"] == model) & (frame["run_count"] == settings["runs"])
        ].copy()
        selected["binary_change_exceeds_target"] = (
            selected["feature_type"].eq("binary")
            & selected["mean_absolute_change"].gt(TOLERANCES["binary_mean_absolute_change"])
        )
        selected["majority_reversals_exceed_target"] = selected["majority_flip_rate"].gt(
            TOLERANCES["majority_flip_rate"]
        )
        selected["ranking_reversals_exceed_target"] = selected["ranking_flip_rate"].gt(
            TOLERANCES["ranking_flip_rate"]
        )
        by_model.append(selected[[
            "model_name", "run_count", "feature", "feature_type",
            "mean_absolute_change", "comparable", "majority_flip_rate", "majority_comparable",
            "ranking_flip_rate", "comparable_rankings", "binary_change_exceeds_target",
            "majority_reversals_exceed_target", "ranking_reversals_exceed_target",
        ]])
    return pd.concat(by_model, ignore_index=True) if by_model else pd.DataFrame()


def _percentage(value):
    return "undefined" if pd.isna(value) else f"{value:.1%}"


def _report(runs, reliability, prevalence, cross, pooled, coverage, decision, flags):
    execution = coverage["execution"]
    status = "Complete" if decision["sample_complete"] else "Partial"
    lines = [
        "# Reliability pilot", "",
        f"{status} checkpoint of {len(runs):,} scheduled tasks on 100 matched training pairs.",
        "Agreement measures annotation consistency. The seven-run aggregate is the internal reference.",
        "", "## Execution", "",
        "| Model | Successful | Pending | Requests | Reported USD | Repairs | Truncated attempts | LLM all-zero successes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, stats in execution.items():
        counts = stats["tasks"]
        lines.append(
            f"| {model} | {counts.get('success', 0):,} | {counts.get('pending', 0):,} | "
            f"{stats['attempts']:,} | ${stats['reported_usd']:.4f} | {stats['validation_repairs']:,} | "
            f"{stats['truncations']:,} | {stats['all_zero_llm_features']:,} |"
        )
    lines.extend([
        "", "## Coverage and agreement", "",
        "| Representation | Complete replies | Complete matched pairs | Pairs with a shared feature |",
        "| --- | ---: | ---: | ---: |",
    ])
    for model, row in coverage["representations"].items():
        lines.append(
            f"| {model} | {row['replies_with_complete_vectors']}/{row['replies']} | "
            f"{row['pairs_with_complete_vectors']}/{row['pairs']} | "
            f"{row['pairs_with_a_shared_feature']}/{row['pairs']} |"
        )
    lines.append("")
    by_model = reliability.merge(prevalence, on=["model_name", "feature", "feature_type"])
    for model, stats in by_model.loc[by_model["feature_type"] == "binary"].groupby("model_name"):
        high = stats.dropna(subset=["positive_agreement"]).nlargest(3, "positive_agreement")
        low = stats.dropna(subset=["positive_agreement"]).nsmallest(3, "positive_agreement")
        if len(high):
            top = ", ".join(
                f"{row.feature} ({_percentage(row.positive_agreement)}, "
                f"prevalence {_percentage(row.nonzero_prevalence)})"
                for row in high.itertuples()
            )
            bottom = ", ".join(
                f"{row.feature} ({_percentage(row.positive_agreement)}, "
                f"prevalence {_percentage(row.nonzero_prevalence)})"
                for row in low.itertuples()
            )
            lines.append(f"- **{model} binary positive agreement.** Highest {top}. Lowest {bottom}.")
    gaps = cross.loc[cross["feature_type"] == "binary"].nlargest(5, "mean_absolute_detection_frequency_difference")
    largest = ", ".join(
        f"{row.feature} ({_percentage(row.mean_absolute_detection_frequency_difference)})"
        for row in gaps.itertuples() if pd.notna(row.mean_absolute_detection_frequency_difference)
    )
    if largest:
        lines.append(f"- **Largest GPT–Gemini binary detection-frequency differences.** {largest}.")
    lines.extend([
        "", "## Repeat-count decision", "",
        "Each model has 127 subsets. Binary majority and paired ranking flips use only comparisons with "
        "decisive, observed values on both sides. Positive agreement is undefined when neither annotation detects a feature.",
        "Coverage is marginal when complete-pair coverage is within one percentage point of seven runs.",
        "", "| Model | Runs | Binary mean change | Majority flips | Pair rank flips | Complete pairs | Disjoint pair rank flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in pooled.itertuples():
        lines.append(
            f"| {row.model_name} | {row.run_count} | {_percentage(row.binary_mean_absolute_change)} | "
            f"{_percentage(row.majority_flip_rate)} | {_percentage(row.ranking_flip_rate)} | "
            f"{_percentage(row.complete_pair_coverage)} | {_percentage(row.disjoint_ranking_flip_rate)} |"
        )
    lines.append("")
    projected = []
    for name, recommendation in decision["models"].items():
        count = recommendation["runs"]
        if count is None:
            lines.append(f"- **{name}.** No repeat count selected from this checkpoint.")
            continue
        if recommendation["plateau_below_seven"]:
            rationale = "Smallest count meeting all pooled tolerances and the coverage rule."
        else:
            rationale = "Seven-run fallback. The pilot did not establish a plateau below seven."
        tasks = recommendation["full_tasks"]
        budget = recommendation["estimated_accounted_usd"]
        projected.append(budget)
        lines.append(f"- **{name}.** {count} runs. {rationale} Estimated {tasks:,} tasks and ${budget:.2f}.")
    if len(projected) == len(decision["models"]):
        accounted_pilot = sum(
            model["reported_usd"] + 0.005 * model["unpriced_attempts"] for model in execution.values()
        )
        ideal_hours = sum(
            model["ideal_request_hours_at_13_workers"] for model in decision["models"].values()
        )
        lines.extend([
            "",
            f"Estimated full training extraction budget is ${sum(projected):.2f} using "
            f"{decision['full_unique_training_inputs']:,} deduplicated training inputs and observed pilot costs. "
            f"Pilot plus full budget is ${accounted_pilot + sum(projected):.2f}. "
            f"Ideal request time is {ideal_hours:.1f} hours at 13 workers. "
            "The estimate includes a $0.005 reservation for each unpriced request.",
        ])
    if not flags.empty:
        exceeds = flags.loc[flags[[column for column in flags if column.endswith("_exceeds_target")
                                  or column.endswith("_exceed_target")]].any(axis=1)]
        for name, frame in exceeds.groupby("model_name"):
            features = ", ".join(frame["feature"])
            lines.append(f"\n**{name} features above a pooled decision tolerance.** {features}.")
    lines.extend([
        "", "A tied binary vote remains missing in the majority statistic. Count standard deviations require "
        "at least two valid runs. The averaged representation requires a valid aggregate from both models.",
    ])
    return "\n".join(lines) + "\n"


def export(pilot, output, *, allow_partial=False):
    configs, artifacts = read_protocol(pilot)
    tasks = load_task_manifest(pilot / "task_manifest.parquet", configs, expected_phase="pilot", **artifacts)
    pairs = pd.read_parquet(pilot / "prepared/pair_manifest.parquet")
    runs = run_features(pilot / "results.sqlite3", tasks, configs, artifacts)
    complete = not runs["status"].eq("pending").any()
    if not complete and not allow_partial:
        raise ValueError("Pilot still has pending tasks. Use --allow-partial for a labeled interim export.")
    model_names = configs["experiment"]["extraction"]["models"]
    features = configs["features"]["features"]
    repeats = configs["experiment"]["phases"]["pilot"]["runs_per_model"]
    replies, arrays = feature_arrays(runs, list(features), model_names, repeats)
    aggregated, matrices = aggregate_features(replies, arrays, features)
    reliability, prevalence, per_reply = within_model(replies, arrays, features)
    cross = cross_model(aggregated, model_names, features)
    stability, matched = analyze_stability(replies, arrays, pairs, features)
    pooled = pooled_stability(stability, matched)
    coverage = coverage_report(runs, matrices, pairs)
    full_inputs = prepare_dataset(phase="full")[2]["unique_extraction_inputs"]
    decision = recommend(pooled, runs, full_inputs=full_inputs, complete=complete)
    flags = _feature_flags(stability, matched, decision)
    decision["frozen_artifact_hashes"] = artifact_hashes(configs, **artifacts)
    decision["frozen_file_hashes"] = json.loads((pilot / "protocol/file_hashes.json").read_text())
    decision["dataset_split"] = "train"
    decision["model_settings"] = {
        name: configs["models"]["models"][name] for name in model_names
    }
    decision["execution_settings"] = configs["experiment"]["execution"]
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "run_features": runs, "feature_reliability": reliability,
        "feature_reliability_by_reply": per_reply, "feature_prevalence": prevalence,
        "cross_model_agreement": cross, "stability_by_run_count": stability,
        "matched_pair_stability": matched, "pooled_stability": pooled,
        "aggregated_features": aggregated,
        **({"repeat_count_feature_diagnostics": flags} if not flags.empty else {}),
        **{f"features_{name}": frame.reset_index() for name, frame in matrices.items()},
    }.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    (output / "coverage_report.json").write_text(json.dumps(coverage, indent=2) + "\n")
    (output / "full_extraction_protocol.json").write_text(json.dumps(decision, indent=2) + "\n")
    report = _report(runs, reliability, prevalence, cross, pooled, coverage, decision, flags)
    (output / "pilot_report.md").write_text(report)
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output", type=Path, help="Defaults to the pilot's analysis directory.")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    output = args.output or args.pilot / "analysis"
    export(args.pilot, output, allow_partial=args.allow_partial)
    print(f"Exported pilot analysis to {output}")


if __name__ == "__main__":
    main()
