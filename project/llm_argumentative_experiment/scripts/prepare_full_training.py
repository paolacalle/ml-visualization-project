"""Prepare the full training workload and import predetermined pilot run slots offline."""

import argparse
import json
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_pilot import EXPERIMENT, PILOT, RESULTS, digest, freeze_protocol, verify_snapshot

from config_loader import load_configs
from config_validator import validate_configs
from dataset_loader import prepare_dataset
from extractor import build_extraction_id
from prompt_builder import build_user_prompt, prompt_hash
from storage import ExtractionStore
from task_manifest import artifact_hashes, build_task_manifest, load_task_manifest, save_task_manifest

FULL = RESULTS / "full_training"
RUNS = {"gpt": 1, "gemini": 3}
ROUTES = {
    "gpt": ("OpenAI", "openai/gpt-5-nano"),
    "gemini": ("Google AI Studio", "google/gemini-2.5-flash-lite"),
}
ATTEMPT_CAP = 52_000
COST_CAP = Decimal("80")
RESERVE = Decimal("0.005")
SCHEDULING_FILES = ("config/experiment.yaml", "src/config_validator.py", "src/task_builder.py")


def load_protocol(protocol):
    configs = load_configs(protocol / "config")
    artifacts = {
        "system_prompt": (protocol / "prompts/system_v3.txt").read_text(encoding="utf-8"),
        "schema": json.loads((protocol / "schemas/extraction_v3.json").read_text(encoding="utf-8")),
    }
    validate_configs(configs)
    return configs, artifacts


def slot(task):
    item = task.extraction_input
    return (item.discussion_id, item.reply_id, task.model_name, task.run_number)


def input_prompt(task):
    value = task.extraction_input
    return prompt_hash(build_user_prompt(value.op_text, value.reply_text))


def identity(task, hashes):
    return build_extraction_id(
        task.extraction_input, task.phase, task.model_name, task.run_number,
        hashes["config_hash"], hashes["system_prompt_hash"], input_prompt(task), hashes["schema_hash"],
    )


def freeze_full_protocol(output, pilot):
    reference = pilot / "protocol"
    files = verify_snapshot(reference)
    live = {name: EXPERIMENT / name for name in files}
    for name in files:
        if name not in SCHEDULING_FILES and digest(live[name]) != files[name]:
            raise ValueError(f"Live protocol differs from the reliability pilot: {name}")
    configs, _ = load_protocol(EXPERIMENT)
    frozen, _ = load_protocol(reference)
    frozen["experiment"]["phases"]["full"]["runs_per_model"] = RUNS
    if configs != frozen or len(configs["features"]["features"]) != 25:
        raise ValueError("Only the full phase's run allocation may differ from the pilot.")
    freeze_protocol(output / "protocol", live)


def reuse_pilot(output, pilot, tasks, hashes):
    old_configs, old_artifacts = load_protocol(pilot / "protocol")
    pilot_tasks = load_task_manifest(
        pilot / "task_manifest.parquet", old_configs, expected_phase="pilot", **old_artifacts,
    )
    old_hashes = artifact_hashes(old_configs, **old_artifacts)
    lookup = {slot(task): task for task in tasks}
    exact = [
        (task, lookup[slot(task)]) for task in pilot_tasks
        if task.run_number <= RUNS[task.model_name] and slot(task) in lookup
    ]
    source = ExtractionStore(pilot / "results.sqlite3", read_only=True)
    target = ExtractionStore(output / "results.sqlite3")
    counts = Counter()
    statuses = {model: Counter() for model in RUNS}
    seen_routes = {model: Counter() for model in RUNS}
    with closing(source.connect()) as old, closing(target.connect()) as new, new:
        new.execute("""
            CREATE TABLE IF NOT EXISTS pilot_reuse (
                extraction_id TEXT PRIMARY KEY REFERENCES extractions(extraction_id),
                pilot_extraction_id TEXT NOT NULL UNIQUE,
                pilot_config_hash TEXT NOT NULL
            )
        """)
        for original, task in exact:
            if original.extraction_input != task.extraction_input:
                raise ValueError(f"Pilot and full input texts differ for {slot(task)}.")
            prior_id = identity(original, old_hashes)
            new_id = identity(task, hashes)
            row = old.execute("SELECT * FROM extractions WHERE extraction_id=?", (prior_id,)).fetchone()
            if row is None:
                raise ValueError(f"Missing predetermined pilot checkpoint {prior_id}.")
            result = json.loads(row["result_json"])
            if (row["phase"] != "pilot" or row["status"] not in {"success", "api_failed", "validation_failed"}
                    or result["schema_hash"] != hashes["schema_hash"]
                    or result["prompt_hash"] != hashes["system_prompt_hash"]
                    or result["user_prompt_hash"] != input_prompt(task)):
                raise ValueError(f"Pilot checkpoint is incompatible: {prior_id}.")
            attempts = old.execute(
                "SELECT * FROM attempts WHERE extraction_id=? ORDER BY attempt_number", (prior_id,),
            ).fetchall()
            if len(attempts) != row["attempt_count"] or len(result["attempts"]) != len(attempts):
                raise ValueError(f"Pilot checkpoint has inconsistent attempt history: {prior_id}.")
            for attempt in result["attempts"]:
                response = attempt["response"] or {}
                if response.get("provider"):
                    route = (response["provider"], response["returned_model"])
                    if route != ROUTES[task.model_name]:
                        raise ValueError(f"Unexpected pilot route for {task.model_name}: {route}.")
                    seen_routes[task.model_name][" | ".join(route)] += 1
            existing = new.execute(
                "SELECT pilot_extraction_id FROM pilot_reuse WHERE extraction_id=?", (new_id,),
            ).fetchone()
            if existing is not None and existing[0] != prior_id:
                raise ValueError(f"Conflicting reuse provenance for task {new_id}.")
            if existing is None:
                result.update(
                    extraction_id=new_id, phase="full", config_hash=hashes["config_hash"],
                    reused_from={"phase": "pilot", "extraction_id": prior_id, "config_hash": old_hashes["config_hash"]},
                )
                values = dict(row)
                values.update(extraction_id=new_id, phase="full", config_hash=hashes["config_hash"],
                              result_json=json.dumps(result, ensure_ascii=False, allow_nan=False))
                new.execute(
                    "INSERT INTO extractions VALUES (:extraction_id,:reply_id,:discussion_id,:phase,:model_name,"
                    ":run_number,:input_hash,:config_hash,:prompt_hash,:status,:attempt_count,:total_cost,"
                    ":timestamp,:result_json)", values,
                )
                new.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?)", [
                    (new_id, *tuple(attempt)[1:]) for attempt in attempts
                ])
                new.execute("INSERT INTO pilot_reuse VALUES (?,?,?)", (new_id, prior_id, old_hashes["config_hash"]))
            counts[task.model_name] += 1
            statuses[task.model_name][row["status"]] += 1
        if new.execute("SELECT count(*) FROM pilot_reuse").fetchone()[0] != sum(counts.values()):
            raise ValueError("The full database contains unexpected pilot reuse records.")
    return dict(counts), statuses, seen_routes


def prepare(output, pilot):
    freeze_full_protocol(output, pilot)
    configs, artifacts = load_protocol(output / "protocol")
    _, pairs, metadata = prepare_dataset(phase="full", output_dir=output / "prepared")
    manifest_path = output / "task_manifest.parquet"
    manifest = build_task_manifest(output / "prepared/extraction_inputs.parquet", configs, "full", **artifacts)
    save_task_manifest(manifest, manifest_path)
    tasks = load_task_manifest(manifest_path, configs, expected_phase="full", **artifacts)
    counts = Counter(task.model_name for task in tasks)
    if (len(pairs) != 3451 or metadata["unique_extraction_inputs"] != 6581
            or counts != {"gpt": 6581, "gemini": 19743}):
        raise ValueError(f"Prepared training workload differs from the expected scope: {counts}.")
    hashes = artifact_hashes(configs, **artifacts)
    reused, statuses, routes = reuse_pilot(output, pilot, tasks, hashes)
    historical = json.loads((pilot / "execution_summary.json").read_text())["models"]
    projections = {}
    for name, count in counts.items():
        history = historical[name]
        pilot_count = sum(history["tasks"].values())
        rate = sum(history["attempts"].values()) / pilot_count
        accounting = (Decimal(history["reported_usd"]) + history["unpriced"] * RESERVE) / pilot_count
        pending = count - reused.get(name, 0)
        projections[name] = {
            "planned": count, "imported": reused.get(name, 0), "pending": pending,
            "attempts_before_reuse": rate * count, "attempts_after_reuse": rate * pending,
            "estimated_usd_before_reuse": float(accounting * count),
            "estimated_usd_after_reuse": float(accounting * pending),
        }
    report = {
        "split": "train", "matched_pairs": len(pairs), "unique_inputs": metadata["unique_extraction_inputs"],
        "feature_count": 25, "scheduled_runs": RUNS, "models": projections,
        "imported_statuses": statuses, "historical_provider_routes_for_reused_slots": routes,
        "estimated_attempt_cap": ATTEMPT_CAP, "estimated_spending_cap_usd": str(COST_CAP),
        "per_attempt_unpriced_reserve_usd": str(RESERVE), "worker_stages": [25, 40, 50],
        **hashes,
    }
    with TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / "preparation_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        path.replace(output / path.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.pilot), indent=2))
