"""Export full-run annotations and scheduled-prefix feature representations."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from prepare_full_training import FULL, RUNS, load_protocol, verify_snapshot
from feature_aggregator import REPLY_KEY, aggregate, feature_arrays
from feature_exporter import _pair_coverage, _valid_values
from storage import ExtractionStore
from task_manifest import load_task_manifest


def read_run_features(output, tasks, features):
    """Stream checkpoint JSON so full raw responses stay in SQLite."""
    store = ExtractionStore(output / "results.sqlite3", read_only=True)
    planned = {
        (task.extraction_input.discussion_id, task.extraction_input.reply_id, task.model_name, task.run_number)
        for task in tasks
    }
    missing = {name: None for name in features}
    rows = []
    with closing(store.connect()) as connection:
        for row in connection.execute("""
            SELECT e.extraction_id, e.discussion_id, e.reply_id, e.model_name, e.run_number,
                   e.status, e.attempt_count, e.result_json, r.pilot_extraction_id
            FROM extractions AS e LEFT JOIN pilot_reuse AS r USING(extraction_id)
        """):
            result = json.loads(row["result_json"])
            discussion, reply, model, run = (row[key] for key in [*REPLY_KEY, "model_name", "run_number"])
            planned.remove((discussion, reply, model, run))
            response = result.get("response") or {}
            rows.append({
                "discussion_id": discussion, "reply_id": reply, "model_name": model, "run_number": run,
                "extraction_id": row["extraction_id"], "status": row["status"], "attempt_count": row["attempt_count"],
                "pilot_extraction_id": row["pilot_extraction_id"], "provider": response.get("provider"),
                "returned_model": response.get("returned_model"), **_valid_values(result, features),
            })
    for discussion, reply, model, run in planned:
        rows.append({
            "discussion_id": discussion, "reply_id": reply, "model_name": model, "run_number": run,
            "status": "pending", "attempt_count": 0, **missing,
        })
    frame = pd.DataFrame(rows).sort_values([*REPLY_KEY, "model_name", "run_number"], ignore_index=True)
    frame[list(features)] = frame[list(features)].astype("Int64")
    return frame


def prefix_features(runs, features):
    matrices = {}
    support = []
    for model, count in RUNS.items():
        replies, arrays = feature_arrays(runs, list(features), [model], count)
        for size in range(1, count + 1):
            name = f"{model}_{size}"
            summary = aggregate(arrays[model][:, :size])
            matrices[name] = pd.DataFrame(summary.mean, index=replies, columns=features)
            supports = pd.DataFrame(summary.valid_runs, index=replies, columns=features)
            support.append(supports.reset_index().melt(
                id_vars=REPLY_KEY, var_name="feature", value_name="valid_runs",
            ).assign(model_name=model, scheduled_runs=size))
    for size in range(1, RUNS["gemini"] + 1):
        gpt, gemini = matrices["gpt_1"], matrices[f"gemini_{size}"]
        matrices[f"concatenated_{size}"] = gpt.add_prefix("gpt__").join(gemini.add_prefix("gemini__"))
        matrices[f"averaged_{size}"] = (gpt + gemini) / 2
    return matrices, pd.concat(support, ignore_index=True)


def export(output, destination, *, allow_partial=False):
    verify_snapshot(output / "protocol")
    configs, artifacts = load_protocol(output / "protocol")
    tasks = load_task_manifest(output / "task_manifest.parquet", configs, expected_phase="full", **artifacts)
    features = configs["features"]["features"]
    runs = read_run_features(output, tasks, features)
    pending = runs["status"].eq("pending").sum()
    if pending and not allow_partial:
        raise ValueError(f"{pending:,} tasks remain pending. Use --allow-partial for a labeled checkpoint export.")
    matrices, support = prefix_features(runs, features)
    pairs = pd.read_parquet(output / "prepared/pair_manifest.parquet")
    report = {
        "complete": bool(not pending), "planned": len(tasks), "pending": int(pending),
        "run_statuses_by_model": {
            model: frame["status"].value_counts().to_dict() for model, frame in runs.groupby("model_name")
        },
        "coverage": {name: _pair_coverage(matrix, pairs) for name, matrix in matrices.items()},
        "prefix_policy": "Use scheduled slots 1 through k, retaining every valid observation in those slots.",
        "averaging_policy": "Equal model weight with both means present. Reuse provenance is in run_features.",
    }
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        runs.to_parquet(stage / "run_features.parquet", index=False)
        support.to_parquet(stage / "feature_support.parquet", index=False)
        for name, matrix in matrices.items():
            matrix.reset_index().to_parquet(stage / f"features_{name}.parquet", index=False)
        (stage / "coverage_report.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(destination / path.name)
    print(f"Saved {len(runs):,} scheduled run slots and {len(matrices)} feature representations to {destination}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    export(args.run, args.output or args.run / "analysis", allow_partial=args.allow_partial)
