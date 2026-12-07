"""Run or inspect the budgeted reliability pilot using its frozen extraction code."""

import argparse
import fcntl
import json
import shlex
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from prepare_pilot import PILOT, verify_snapshot

ATTEMPT_CAP = 8400
COST_CAP = Decimal("10")
RESERVE = Decimal("0.005")
ROUTES = {
    "gpt": ("OpenAI", "openai/gpt-5-nano"),
    "gemini": ("Google AI Studio", "google/gemini-2.5-flash-lite"),
}


def summarize(database):
    models = {
        name: {"tasks": Counter(), "attempts": Counter(), "routes": Counter(),
               "reported_usd": Decimal(0), "unpriced": 0, "repairs": 0,
               "truncated": 0, "all_zero_successes": 0, "elapsed_seconds": 0.0}
        for name in ROUTES
    }
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            rows = connection.execute("SELECT model_name, status, result_json FROM extractions")
            for name, status, payload in rows:
                result = json.loads(payload)
                model = models[name]
                model["tasks"][status] += 1
                vector = result["feature_vector"]
                if status == "success" and vector and all(value == 0 for value in vector.values()):
                    model["all_zero_successes"] += 1
                for attempt in result["attempts"]:
                    response = attempt["response"] or {}
                    cost = (response.get("usage") or {}).get("cost")
                    model["attempts"][attempt["status"]] += 1
                    model["repairs"] += attempt.get("request_kind") == "validation_repair"
                    model["truncated"] += response.get("finish_reason") == "length"
                    model["elapsed_seconds"] += attempt.get("elapsed_seconds") or 0
                    if response.get("provider"):
                        route = f"{response['provider']} | {response.get('returned_model')}"
                        model["routes"][route] += 1
                    if cost is None:
                        model["unpriced"] += 1
                    else:
                        model["reported_usd"] += Decimal(str(cost))
    return models


def usage(models):
    attempts = sum(sum(model["attempts"].values()) for model in models.values())
    reported = sum((model["reported_usd"] for model in models.values()), Decimal(0))
    unpriced = sum(model["unpriced"] for model in models.values())
    return attempts, reported, unpriced


def write_summary(output, models, state):
    attempts, reported, unknown = usage(models)
    summary = {
        "state": state,
        "planned_tasks": 2800,
        "persisted_tasks": sum(sum(model["tasks"].values()) for model in models.values()),
        "attempts": attempts,
        "reported_usd": str(reported),
        "unpriced_attempts": unknown,
        "accounted_usd": str(reported + unknown * RESERVE),
        "attempt_cap": ATTEMPT_CAP,
        "estimated_cost_cap_usd": str(COST_CAP),
        "reserve_per_attempt_usd": str(RESERVE),
        "models": models,
    }
    stage = output / "execution_summary.tmp"
    stage.write_text(json.dumps(summary, default=str, indent=2) + "\n")
    stage.replace(output / "execution_summary.json")
    return summary


def invoke(output, *, workers, attempts, spending):
    protocol = output / "protocol"
    command = [
        sys.executable, "-u", str(protocol / "scripts/run_experiment.py"), "--phase", "pilot",
        "--resume", "--workers", str(workers),
        "--max-attempts", str(attempts), "--max-cost", str(spending),
        "--reserve-per-attempt", str(RESERVE), "--manifest", str(output / "task_manifest.parquet"),
        "--database", str(output / "results.sqlite3"), "--config-dir", str(protocol / "config"),
        "--system-prompt", str(protocol / "prompts/system_v3.txt"),
        "--schema", str(protocol / "schemas/extraction_v3.json"),
    ]
    print(shlex.join(command), flush=True)
    return subprocess.run(command, check=False).returncode


def execute(output):
    verify_snapshot(output / "protocol")
    database = output / "results.sqlite3"
    models = summarize(database)
    warmup = output / "warmup.json"
    if not warmup.is_file():
        attempts, reported, unpriced = usage(models)
        remaining = 80 - attempts
        remaining_usd = Decimal("0.40") - reported - unpriced * RESERVE
        if remaining > 0 and remaining_usd > 0:
            code = invoke(output, workers=3, attempts=remaining, spending=remaining_usd)
            models = summarize(database)
            if code not in (0, 1):
                write_summary(output, models, f"warm-up exited {code}")
                return code
        for name, (provider, model_id) in ROUTES.items():
            observed = models[name]["routes"]
            if set(observed) != {f"{provider} | {model_id}"}:
                write_summary(output, models, f"warm-up needs route verification for {name}")
                return 2
        warmup.write_text(json.dumps(write_summary(output, models, "warm-up verified"), default=str, indent=2))
        print("Both V2 routes verified from persisted attempts.", flush=True)

    attempts, reported, unpriced = usage(models)
    remaining = ATTEMPT_CAP - attempts
    remaining_usd = COST_CAP - reported - unpriced * RESERVE
    if remaining <= 0 or remaining_usd <= 0:
        write_summary(output, models, "budget exhausted")
        return 1

    workers = 3 if sum(model["attempts"]["api_failed"] - model["truncated"] for model in models.values()) > 2 else 13
    code = invoke(output, workers=workers, attempts=remaining, spending=remaining_usd)
    models = summarize(database)
    persisted = sum(sum(model["tasks"].values()) for model in models.values())
    state = "complete" if persisted == 2800 else f"stopped with exit code {code}"
    write_summary(output, models, state)
    return code if code not in (0, 1) else int(state != "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    parser.add_argument("--execute", action="store_true", help="Start API requests under the pilot limits.")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.execute:
        models = summarize(output / "results.sqlite3")
        print(json.dumps(models, default=str, indent=2))
        return 0
    with (output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(output)


if __name__ == "__main__":
    sys.exit(main())
