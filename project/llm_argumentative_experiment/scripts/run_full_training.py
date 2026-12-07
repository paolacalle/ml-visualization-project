"""Dry-run or execute the checkpointed full training workload."""

import argparse
import json
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from threading import Event
from time import perf_counter
from itertools import islice
from pathlib import Path

import numpy as np

from prepare_full_training import (
    ATTEMPT_CAP, COST_CAP, EXPERIMENT, FULL, RESERVE, ROUTES, RUNS, digest, identity, load_protocol,
    verify_snapshot,
)
from batch_runner import _exclusive_batch, run_batch
from budget import BatchBudget
from client import ExtractionClient, build_generation_schema
from extractor import ArgumentativeExtractor
from runner import ExperimentRunner
from storage import ExtractionStore
from task_manifest import artifact_hashes, load_task_manifest

WORKER_LEVELS = (12, 25, 40, 50)
WARMUP_WORKERS = 25


class ProviderKeyLimit(RuntimeError):
    """The provider key's account-level spending limit stopped request admission."""


def key_limit_error(error):
    return (error and error.get("status_code") in (402, 403)
            and "key limit exceeded" in error.get("message", "").lower())


class TimedStore(ExtractionStore):
    """Track checkpoint write latency with the frozen storage implementation."""

    def __init__(self, path):
        super().__init__(path)
        self.write_times = []
        self.key_limit = Event()

    def save_result(self, result):
        start = perf_counter()
        try:
            super().save_result(result)
            if any(key_limit_error(attempt.error) for attempt in result.attempts):
                self.key_limit.set()
        finally:
            self.write_times.append(perf_counter() - start)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ledger(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS full_waves (
            id INTEGER PRIMARY KEY,
            started_utc TEXT NOT NULL,
            workers INTEGER NOT NULL,
            planned INTEGER NOT NULL,
            prior_live_tasks INTEGER NOT NULL,
            state TEXT NOT NULL,
            uncertain_attempts INTEGER NOT NULL DEFAULT 0,
            metrics_json TEXT
        );
        CREATE TABLE IF NOT EXISTS account_blocked_checkpoints (
            id INTEGER PRIMARY KEY,
            extraction_id TEXT NOT NULL,
            archived_utc TEXT NOT NULL,
            checkpoint_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS account_blocked_attempts (
            checkpoint_id INTEGER NOT NULL REFERENCES account_blocked_checkpoints(id),
            attempt_number INTEGER NOT NULL,
            cost REAL,
            row_json TEXT NOT NULL,
            PRIMARY KEY (checkpoint_id, attempt_number)
        );
    """)


def usage(connection):
    """Count live attempts only, keeping a reservation for missing charges."""
    attempts = unpriced = unbilled_rejections = 0
    reported = Decimal(0)
    for cost, rejected_before_inference, count in connection.execute("""
        SELECT cost, rejected_before_inference, count(*) FROM (
            SELECT cost, 0 AS rejected_before_inference FROM attempts AS a
            WHERE NOT EXISTS (SELECT 1 FROM pilot_reuse AS r WHERE r.extraction_id=a.extraction_id)
            UNION ALL
            SELECT cost,
                CASE WHEN cost IS NULL
                          AND json_extract(row_json, '$.status') = 'api_failed'
                          AND json_type(row_json ->> '$.attempt_json', '$.response') = 'null'
                          AND json_extract(row_json ->> '$.attempt_json', '$.error.status_code') IN (402, 403)
                          AND lower(json_extract(row_json ->> '$.attempt_json', '$.error.message'))
                              LIKE '%key limit exceeded (total limit)%'
                     THEN 1 ELSE 0 END AS rejected_before_inference
            FROM account_blocked_attempts
        ) GROUP BY cost, rejected_before_inference
    """):
        attempts += count
        if cost is None:
            unpriced += count
            unbilled_rejections += rejected_before_inference * count
        else:
            reported += Decimal(str(cost)) * count
    uncertain = connection.execute(
        "SELECT coalesce(sum(uncertain_attempts), 0) FROM full_waves"
    ).fetchone()[0]
    live = connection.execute("""
        SELECT count(*) FROM extractions AS e
        WHERE NOT EXISTS (SELECT 1 FROM pilot_reuse AS r WHERE r.extraction_id=e.extraction_id)
    """).fetchone()[0]
    blocked = connection.execute("SELECT count(*) FROM account_blocked_checkpoints").fetchone()[0]
    return {
        "live_tasks": live, "live_attempts": attempts, "reported_usd": reported,
        "account_blocked_checkpoints": blocked,
        "unpriced_attempts": unpriced, "unbilled_key_limit_rejections": unbilled_rejections,
        "interrupted_attempt_reserve": uncertain,
        "accounted_attempts": attempts + uncertain,
        "accounted_usd": reported + (unpriced - unbilled_rejections + uncertain) * RESERVE,
    }


def recover_interrupted(connection, attempts_per_task):
    """Charge a conservative reservation for tasks that lost their checkpoint."""
    totals = usage(connection)
    for wave in connection.execute("SELECT * FROM full_waves WHERE state='running'").fetchall():
        remaining = max(0, wave["planned"] - (totals["live_tasks"] - wave["prior_live_tasks"]))
        # The batch runner can lose at most its in-flight slots before it stops dispatching.
        uncertain = min(remaining, wave["workers"]) * attempts_per_task
        connection.execute(
            "UPDATE full_waves SET state='interrupted', uncertain_attempts=? WHERE id=?",
            (uncertain, wave["id"]),
        )


def wave_status(connection, ids, elapsed, write_times):
    rates = {name: Counter() for name in ROUTES}
    routes = {name: Counter() for name in ROUTES}
    latency = []
    charged = {name: Decimal(0) for name in ROUTES}
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        f"SELECT model_name, status, result_json FROM extractions WHERE extraction_id IN ({placeholders})", ids,
    )
    for name, status, payload in rows:
        result = json.loads(payload)
        stats = rates[name]
        stats[f"tasks_{status}"] += 1
        for attempt in result["attempts"]:
            response = attempt["response"] or {}
            error = attempt["error"] or {}
            stats["attempts"] += 1
            stats["repairs"] += attempt["request_kind"] == "validation_repair"
            stats["retries"] += attempt["request_kind"] != "generation"
            stats["api_errors"] += attempt["status"] == "api_failed"
            stats["truncations"] += response.get("finish_reason") == "length"
            stats["key_limit_rejections"] += bool(key_limit_error(error))
            stats["rate_limits"] += error.get("status_code") == 429 or error.get("category") == "rate_limit"
            stats["retryable_api_errors"] += attempt["status"] == "api_failed" and attempt["retryable"]
            if response.get("provider"):
                routes[name][f"{response['provider']} | {response.get('returned_model')}"] += 1
            if response.get("latency_seconds") is not None:
                latency.append(response["latency_seconds"])
            cost = (response.get("usage") or {}).get("cost")
            if cost is None:
                stats["unpriced_attempts"] += 1
            else:
                charged[name] += Decimal(str(cost))
    tasks = sum(sum(v for k, v in stats.items() if k.startswith("tasks_")) for stats in rates.values())
    return {
        "completed_tasks": tasks, "elapsed_seconds": round(elapsed, 3),
        "tasks_per_minute": round(tasks * 60 / max(elapsed, 0.001), 2),
        "api_latency_p50_seconds": float(np.median(latency)) if latency else None,
        "api_latency_p95_seconds": float(np.quantile(latency, 0.95)) if latency else None,
        "checkpoint_p95_seconds": float(np.quantile(write_times, 0.95)) if write_times else None,
        "checkpoints_over_one_second": sum(duration >= 1 for duration in write_times),
        "models": rates, "observed_routes": routes, "reported_usd_by_model": charged,
    }


def worker_decision(workers, data):
    """Ramp one stage at a time and step down when throttling or persistence worsens."""
    reasons = []
    for model, stats in data["models"].items():
        if stats["rate_limits"] >= 2:
            reasons.append(f"{model} rate limiting")
        if stats["retryable_api_errors"] >= 3 and stats["retryable_api_errors"] / stats["attempts"] >= .02:
            reasons.append(f"{model} transient API failure rate")
    if ((data["checkpoint_p95_seconds"] or 0) >= 0.5 or data["checkpoints_over_one_second"] >= 3):
        reasons.append("slow SQLite checkpoints")
    index = WORKER_LEVELS.index(workers)
    if reasons:
        return WORKER_LEVELS[max(0, index - 1)], ", ".join(reasons)
    return WORKER_LEVELS[min(index + 1, len(WORKER_LEVELS) - 1)], "healthy wave"


def route_problems(data, *, verify_both=False):
    reasons = []
    for name, providers in data["observed_routes"].items():
        expected = " | ".join(ROUTES[name])
        if set(providers) - {expected}:
            reasons.append(f"Unexpected {name} route: {', '.join(providers)}")
        if verify_both and expected not in providers:
            reasons.append(f"Could not verify {name} on a live response")
    return reasons


def write_notes(output, connection, state):
    totals = usage(connection)
    summary = {
        "state": state, **totals, "attempt_cap": ATTEMPT_CAP, "estimated_spending_cap_usd": COST_CAP,
        "waves": [
            dict(row) | {"metrics_json": json.loads(row["metrics_json"]) if row["metrics_json"] else None}
            for row in connection.execute("SELECT * FROM full_waves ORDER BY id")
        ],
    }
    path = output / "execution_summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, default=str, indent=2) + "\n")
    temp.replace(path)
    lines = [
        "# Full training extraction notes", "", f"Run state is **{state}**.", "",
        f"New checkpoints {totals['live_tasks']:,} · New attempts {totals['live_attempts']:,} · "
        f"Reported spend ${totals['reported_usd']:.4f} · Accounted spend ${totals['accounted_usd']:.4f}",
        "", "Pilot reuse contributes 800 scheduled observations. Their historical costs are recorded in the "
        "checkpoint database and excluded from new spending.",
        "", "| Wave | Workers | Tasks | Tasks/min | API p50/p95 (s) | SQLite p95 (s) | Repairs | Retries | 429 | Retryable API errors | Truncations | Reported USD | Decision |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    if totals["account_blocked_checkpoints"]:
        lines[6:6] = [
            f"{totals['account_blocked_checkpoints']:,} account-blocked checkpoints were archived for requeue. "
            "Historical wave counts include those checkpoints. "
            f"All archived attempts count toward the request cap. The spending ledger excludes the reserve "
            f"for {totals['unbilled_key_limit_rejections']:,} explicit lifetime-limit rejections with no "
            "inference response. Reported charges and unresolved reserves are carried forward. "
            "[OpenRouter pricing](https://openrouter.ai/pricing#are-failed-or-fallback-attempts-billed)", "",
        ]
    for wave in summary["waves"]:
        data = wave["metrics_json"]
        if data is None:
            lines.append(
                f"| {wave['id']} | {wave['workers']} | | | | | | | | | | | "
                f"{wave['state']} with {wave['uncertain_attempts']} attempts reserved |"
            )
            continue
        combined = sum((Counter(model) for model in data["models"].values()), Counter())
        lines.append(
            f"| {wave['id']} | {wave['workers']} | {data['completed_tasks']} | {data['tasks_per_minute']:.1f} | "
            f"{data['api_latency_p50_seconds']} / {data['api_latency_p95_seconds']} | {data['checkpoint_p95_seconds']} | "
            f"{combined['repairs']} | {combined['retries']} | {combined['rate_limits']} | "
            f"{combined['retryable_api_errors']} | {combined['truncations']} | "
            f"${sum(Decimal(str(value)) for value in data['reported_usd_by_model'].values()):.4f} | "
            f"{data['decision']} |"
        )
    path = output / "supplementary_notes.md"
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(path)


def archive_key_limit(output):
    """Requeue only provider account-limit failures, retaining their full paid and rejected history."""
    store = ExtractionStore(output / "results.sqlite3")
    with _exclusive_batch(output / "full-controller"), closing(store.connect()) as connection:
        ledger(connection)
        if connection.execute("SELECT count(*) FROM full_waves WHERE state='running'").fetchone()[0]:
            raise ValueError("Recover the interrupted wave ledger before archiving provider failures.")
        with connection:
            blocked = connection.execute("""
                SELECT e.* FROM extractions AS e
                WHERE e.status='api_failed'
                AND json_extract(e.result_json, '$.error.status_code') IN (402,403)
                AND lower(json_extract(e.result_json, '$.error.message')) LIKE '%key limit exceeded%'
                AND NOT EXISTS (SELECT 1 FROM pilot_reuse AS r WHERE r.extraction_id=e.extraction_id)
            """).fetchall()
            before = usage(connection)
            now = utc_now()
            for checkpoint in blocked:
                key = checkpoint["extraction_id"]
                archive_id = connection.execute(
                    "INSERT INTO account_blocked_checkpoints(extraction_id,archived_utc,checkpoint_json) VALUES (?,?,?)",
                    (key, now, json.dumps(dict(checkpoint))),
                ).lastrowid
                attempts = connection.execute("SELECT * FROM attempts WHERE extraction_id=?", (key,)).fetchall()
                if len(attempts) != checkpoint["attempt_count"]:
                    raise ValueError(f"Incomplete account-blocked attempt history for {key}.")
                connection.executemany("INSERT INTO account_blocked_attempts VALUES (?,?,?,?)", [
                    (archive_id, row["attempt_number"], row["cost"], json.dumps(dict(row)))
                    for row in attempts
                ])
                connection.execute("DELETE FROM extractions WHERE extraction_id=?", (key,))
            after = usage(connection)
            for key in ("live_attempts", "reported_usd", "unpriced_attempts", "accounted_attempts"):
                if before[key] != after[key]:
                    raise ValueError(f"Requeue changed global budget accounting for {key}.")
            released = after["unbilled_key_limit_rejections"] - before["unbilled_key_limit_rejections"]
            if before["accounted_usd"] - after["accounted_usd"] != released * RESERVE:
                raise ValueError("Requeue changed reserves beyond verified key-limit rejections.")
        write_notes(output, connection, "paused at provider key limit")
        return len(blocked)


def verify_workload(output):
    hashes = verify_snapshot(output / "protocol")
    if any(digest(EXPERIMENT / name) != sha for name, sha in hashes.items()):
        raise ValueError("Runtime files differ from the prepared full-training snapshot.")
    configs, artifacts = load_protocol(output / "protocol")
    tasks = load_task_manifest(output / "task_manifest.parquet", configs, expected_phase="full", **artifacts)
    if Counter(task.model_name for task in tasks) != {"gpt": 6581, "gemini": 19743}:
        raise ValueError("The full run requires the exact asymmetric training workload.")
    # Verify the frozen request builder without initializing the SDK or reading credentials.
    client = object.__new__(ExtractionClient)
    client.config = configs["models"]
    client.generation_schema = build_generation_schema(artifacts["schema"])
    for name, (_, model_id) in ROUTES.items():
        request = client.build_request(name, artifacts["system_prompt"], "{}")
        if (request["model"] != model_id or request["max_tokens"] != 8192
                or request["response_format"]["type"] != "json_schema"
                or request["extra_body"]["provider"] != {"allow_fallbacks": False, "require_parameters": True}):
            raise ValueError(f"Unexpected frozen request spec for {name}.")
        if name == "gpt" and request["extra_body"].get("reasoning") != {"effort": "low"}:
            raise ValueError("GPT must retain low reasoning.")
    artifacts_digest = artifact_hashes(configs, **artifacts)
    ids = {identity(task, artifacts_digest): task for task in tasks}
    if len(ids) != len(tasks):
        raise ValueError("The full task manifest includes duplicate extraction identities.")
    store = ExtractionStore(output / "results.sqlite3", read_only=True)
    with closing(store.connect()) as connection:
        saved = {row[0] for row in connection.execute("SELECT extraction_id FROM extractions")}
        imported = Counter(dict(connection.execute("""
            SELECT model_name, count(*) FROM extractions JOIN pilot_reuse USING(extraction_id)
            GROUP BY model_name
        """)))
    if saved - ids.keys() or imported != {"gpt": 200, "gemini": 600}:
        raise ValueError("The checkpoint database does not match the prepared manifest and reuse plan.")
    return configs, artifacts, ids, saved, imported


def execute(output, configs, artifacts, ids, *, start_workers=WARMUP_WORKERS,
            attempt_cap=None, cost_cap=None, budget_factory=BatchBudget,
            progress_writer=write_notes, spend=usage):
    if attempt_cap is None:
        attempt_cap = ATTEMPT_CAP
    if cost_cap is None:
        cost_cap = COST_CAP
    database = output / "results.sqlite3"
    worker_store = TimedStore(database)
    extractor = ArgumentativeExtractor(configs, **artifacts)
    runner = ExperimentRunner(extractor, worker_store, resume=True)
    attempts_per_task = extractor.max_retries + 1
    with _exclusive_batch(output / "full-controller"), closing(worker_store.connect()) as connection:
        with connection:
            ledger(connection)
            recover_interrupted(connection, attempts_per_task)
        saved = {row[0] for row in connection.execute("SELECT extraction_id FROM extractions")}
        pending = iter([(key, task) for key, task in ids.items() if key not in saved])
        previous = connection.execute("SELECT state, metrics_json FROM full_waves ORDER BY id DESC LIMIT 1").fetchone()
        # A restarted process reconfirms both routes in its first wave.
        workers = start_workers
        if previous is not None and previous["state"] == "interrupted":
            progress_writer(output, connection, "resuming after interruption")
        first = True
        while True:
            wave = list(islice(pending, 200 if workers < 50 else 600))
            if not wave:
                progress_writer(output, connection, "complete")
                return 0
            totals = spend(connection)
            remaining_attempts = attempt_cap - totals["accounted_attempts"]
            remaining_cost = cost_cap - totals["accounted_usd"]
            if remaining_attempts < attempts_per_task or remaining_cost < RESERVE * attempts_per_task:
                progress_writer(output, connection, "global budget stop")
                return 1
            budget = budget_factory(remaining_attempts, remaining_cost, RESERVE)
            with connection:
                wave_id = connection.execute("""
                    INSERT INTO full_waves(started_utc,workers,planned,prior_live_tasks,state)
                    VALUES (?,?,?,?, 'running')
                """, (utc_now(), workers, len(wave), totals["live_tasks"])).lastrowid
            worker_store.write_times.clear()
            start = perf_counter()
            def check_provider(_summary):
                if worker_store.key_limit.is_set():
                    raise ProviderKeyLimit("The extraction provider key reached its spending limit.")

            try:
                result = run_batch(
                    [task for _, task in wave], runner, workers=workers, budget=budget,
                    on_progress=check_provider,
                )
            except ProviderKeyLimit:
                with connection:
                    recover_interrupted(connection, attempts_per_task)
                progress_writer(output, connection, "paused at provider key limit")
                print("Provider key limit reached. New admission stopped.", flush=True)
                return 3
            except BaseException:
                with connection:
                    recover_interrupted(connection, attempts_per_task)
                progress_writer(output, connection, "interrupted")
                raise
            data = wave_status(connection, [key for key, _ in wave], perf_counter() - start, worker_store.write_times)
            next_workers, reason = worker_decision(workers, data)
            route_issues = route_problems(data, verify_both=first and not result.stop_reason and len(wave) >= 4)
            first = False
            data["decision"] = "; ".join(route_issues) if route_issues else (
                result.stop_reason or f"{reason}, next workers {next_workers}"
            )
            data["next_workers"] = next_workers
            with connection:
                connection.execute("UPDATE full_waves SET state='closed', metrics_json=? WHERE id=?",
                                   (json.dumps(data, default=str), wave_id))
            state = "route verification stop" if route_issues else "global budget stop" if result.stop_reason else "running"
            progress_writer(output, connection, state)
            print(f"Wave {wave_id} at {workers} workers — {data['completed_tasks']} saved, "
                  f"{data['tasks_per_minute']:.1f}/min, {data['decision']}.", flush=True)
            if route_issues or result.stop_reason:
                return 2 if route_issues else 1
            workers = next_workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Start paid requests for the verified training workload.")
    action.add_argument("--archive-key-limit", action="store_true", help="Archive and requeue account-limit failures offline.")
    parser.add_argument("--start-workers", type=int, choices=WORKER_LEVELS, default=WARMUP_WORKERS)
    args = parser.parse_args()
    configs, artifacts, ids, saved, imported = verify_workload(args.output)
    if args.archive_key_limit:
        print(f"Archived and requeued {archive_key_limit(args.output):,} account-limit checkpoints.")
        return 0
    if args.execute:
        return execute(args.output, configs, artifacts, ids, start_workers=args.start_workers)
    print(f"Offline dry-run — {len(ids):,} scheduled, {sum(imported.values()):,} reused, {len(ids)-len(saved):,} pending.")
    for name, (provider, model_id) in ROUTES.items():
        print(f"  {name}: {RUNS[name]} runs, {imported[name]} reused; frozen request for {model_id}, historical route {provider}.")
    print("Worker stages 25 → 40 → 50; monitor and reduce for rate limits, transient failures, or SQLite contention.")
    print(f"Global run guards — {ATTEMPT_CAP:,} attempts, ${COST_CAP} estimated cost, ${RESERVE} reserved per unpriced attempt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
