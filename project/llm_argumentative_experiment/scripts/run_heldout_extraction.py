"""Execute the verified held-out manifest using the cumulative training controller."""

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
from functools import partial
import json
from pathlib import Path

from prepare_heldout_extraction import HELDOUT, PHASE
from prepare_full_training import EXPERIMENT, RESERVE, ROUTES, identity, load_protocol
from prepare_pilot import digest, verify_snapshot
from budget import BatchBudget
from client import ExtractionClient, build_generation_schema
from evaluate_predictive_pilot import input_fingerprint
from run_full_training import WORKER_LEVELS, execute, usage
from storage import ExtractionStore
from task_manifest import artifact_hashes, load_task_manifest

COST_LIMIT = Decimal("28")
PENDING_RESERVE = Decimal("0.02")
EXPECTED = {"gemini": 4548, "gpt": 1516}


class HeldoutBudget(BatchBudget):
    """Hold extra allowance for outstanding paid requests without inflating reported charges."""

    def blocking_limit(self, *, attempts, accounted_cost, reserved_attempts):
        extra = (PENDING_RESERVE - self.reserve_per_attempt) * reserved_attempts
        return super().blocking_limit(
            attempts=attempts, accounted_cost=accounted_cost + extra, reserved_attempts=reserved_attempts,
        )


def heldout_usage(connection):
    totals = usage(connection)
    totals["accounted_usd"] += (
        PENDING_RESERVE - RESERVE
    ) * totals["interrupted_attempt_reserve"]
    return totals


def write_progress(output, connection, state, *, attempts):
    totals = heldout_usage(connection)
    waves = [dict(row) for row in connection.execute("SELECT * FROM full_waves ORDER BY id")]
    for wave in waves:
        if wave["metrics_json"]:
            wave["metrics_json"] = json.loads(wave["metrics_json"])
    summary = {
        "state": state, **totals, "attempt_cap": attempts, "cost_cap_usd": COST_LIMIT,
        "pending_reserve_per_attempt_usd": PENDING_RESERVE, "waves": waves,
    }
    path = output / "execution_summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, default=str, indent=2) + "\n")
    temp.replace(path)
    print(f"Held-out {state} · {totals['live_tasks']:,} saved · "
          f"${totals['reported_usd']:.4f} reported · ${totals['accounted_usd']:.4f} accounted", flush=True)


def verify_workload(output):
    frozen = output / "protocol"
    hashes = verify_snapshot(frozen)
    for name, sha in hashes.items():
        if name.startswith(("src/", "scripts/")) and digest(EXPERIMENT / name) != sha:
            raise ValueError(f"Runtime extraction file differs from the held-out protocol: {name}")
    config, artifacts = load_protocol(frozen)
    metadata = json.loads((output / "extraction_preparation.json").read_text())
    manifest = output / "task_manifest.parquet"
    if input_fingerprint(manifest) != metadata["manifest_sha256"]:
        raise ValueError("The held-out task manifest changed.")
    tasks = load_task_manifest(manifest, config, expected_phase=PHASE, **artifacts)
    protocol_hashes = artifact_hashes(config, **artifacts)
    if Counter(task.model_name for task in tasks) != EXPECTED or protocol_hashes != metadata["heldout_protocol_hashes"]:
        raise ValueError("Held-out plan differs from the validated schedule.")
    ids = {identity(task, protocol_hashes): task for task in tasks}
    if len(ids) != len(tasks):
        raise ValueError("Duplicate held-out extraction identities.")
    client = object.__new__(ExtractionClient)
    client.config = config["models"]
    client.generation_schema = build_generation_schema(artifacts["schema"])
    for name, (_, model_id) in ROUTES.items():
        request = client.build_request(name, artifacts["system_prompt"], "{}")
        if (request["model"] != model_id or request["max_tokens"] != 8192
                or request["response_format"]["type"] != "json_schema"
                or request["extra_body"]["provider"] != {"allow_fallbacks": False, "require_parameters": True}
                or (name == "gpt" and request["extra_body"].get("reasoning") != {"effort": "low"})):
            raise ValueError(f"Unexpected frozen {name} request.")
    return config, artifacts, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HELDOUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--start-workers", type=int, default=25, choices=WORKER_LEVELS)
    args = parser.parse_args()
    config, artifacts, ids = verify_workload(args.output)
    attempts = len(ids) * (config["experiment"]["execution"]["max_retries"] + 1)
    print(f"Verified {len(ids):,} frozen slots, cumulative ${COST_LIMIT} cap, "
          f"${PENDING_RESERVE} reserved per possible outstanding attempt.", flush=True)
    if not args.execute:
        return 0
    store = ExtractionStore(args.output / "results.sqlite3")
    with closing(store.connect()) as connection, connection:
        # The shared controller separates imported slots from new spend. Held-out does not import slots.
        connection.execute("CREATE TABLE IF NOT EXISTS pilot_reuse (extraction_id TEXT PRIMARY KEY)")
        if connection.execute("SELECT count(*) FROM pilot_reuse").fetchone()[0]:
            raise ValueError("Held-out checkpoints must not reuse training annotations.")
        for key, phase in connection.execute("SELECT extraction_id,phase FROM extractions"):
            if key not in ids or phase != PHASE:
                raise ValueError("The checkpoint database contains a non-held-out extraction.")
    return execute(
        args.output, config, artifacts, ids, start_workers=args.start_workers,
        attempt_cap=attempts, cost_cap=COST_LIMIT, budget_factory=HeldoutBudget,
        progress_writer=partial(write_progress, attempts=attempts), spend=heldout_usage,
    )


if __name__ == "__main__":
    raise SystemExit(main())
