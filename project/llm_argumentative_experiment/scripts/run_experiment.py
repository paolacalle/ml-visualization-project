"""Inspect or run an argumentative extraction phase."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT / "src"))

from batch_runner import run_batch
from budget import BatchBudget
from client import ExtractionClient
from config_loader import load_configs
from config_validator import validate_configs
from dataset_loader import DEFAULT_MANIFESTS, prepare_dataset
from extractor import ArgumentativeExtractor, build_extraction_id, hash_payload
from prompt_builder import build_user_prompt, prompt_hash
from runner import ExperimentRunner
from storage import ExtractionStore
from task_builder import summarize_tasks
from task_manifest import artifact_hashes, build_task_manifest, load_task_manifest, save_task_manifest


def _parse_decimal(value):
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("Expected a decimal amount in USD.") from error


def _manifest_path(args, configs, artifacts, scratch, protocol_tag):
    if args.manifest is not None:
        return args.manifest
    filename = f"task_manifest-{protocol_tag}.parquet" if protocol_tag else "task_manifest.parquet"
    default = DEFAULT_MANIFESTS / args.phase / filename
    if default.is_file():
        return default
    directory = scratch / args.phase if args.dry_run else default.parent
    prepared = default.with_name("extraction_inputs.parquet")
    if not prepared.is_file():
        prepare_dataset(
            phase=args.phase,
            seed=configs["experiment"]["experiment"]["seed"],
            output_dir=directory,
        )
        prepared = directory / "extraction_inputs.parquet"
    manifest = build_task_manifest(prepared, configs, args.phase, **artifacts)
    destination = directory / filename
    save_task_manifest(manifest, destination)
    return destination


def _checkpoint_statuses(tasks, database, configs, system_prompt, schema):
    if not database.is_file():
        return {}
    store = ExtractionStore(database, read_only=True)
    hashes = artifact_hashes(configs, system_prompt, schema)
    statuses = {}
    for task in tasks:
        item = task.extraction_input
        user_digest = prompt_hash(build_user_prompt(item.op_text, item.reply_text))
        extraction_id = build_extraction_id(
            item, task.phase, task.model_name, task.run_number,
            hashes["config_hash"], hashes["system_prompt_hash"], user_digest, hashes["schema_hash"],
        )
        status = store.get_status(extraction_id)
        if status is not None:
            statuses[task] = status
    return statuses


def _historical_cost(pending, models):
    """Use comparable costs already recorded by the connection tests."""
    if not pending:
        return Decimal(0)
    observed = defaultdict(list)
    fixtures = EXPERIMENT / "experiments" / "connection_test"
    for path in fixtures.glob("*.json"):
        response = json.loads(path.read_text(encoding="utf-8"))
        cost = (response.get("usage") or {}).get("cost")
        if cost is not None and response.get("finish_reason") == "stop":
            observed[response.get("requested_model"), response.get("response_format")].append(
                Decimal(str(cost))
            )
    estimate = Decimal(0)
    for name, count in Counter(task.model_name for task in pending).items():
        model = models["models"][name]
        mode = model.get("response_format", models["defaults"].get("response_format", "json_object"))
        costs = observed.get((model["model_id"], mode))
        if not costs:
            return None
        estimate += count * sum(costs) / len(costs)
    return estimate


def _dry_run(args, tasks, configs, artifacts, budget, resume):
    statuses = _checkpoint_statuses(tasks, args.database, configs, **artifacts)
    pending = [task for task in tasks if task not in statuses]
    models = configs["models"]
    counts = summarize_tasks(tasks)
    print(f"{args.phase} dry-run — {len(tasks):,} planned tasks, {len(pending):,} pending")
    for name, count in counts["tasks_by_model"].items():
        print(f"  {name} ({models['models'][name]['model_id']}) — {count:,} planned")
    successful = sum(status == "success" for status in statuses.values())
    print(f"Checkpoints — {successful:,} successful, {len(statuses) - successful:,} failed")
    if statuses and not resume:
        print("Resume is disabled. Existing checkpoints will stop execution when encountered.")

    max_attempts_per_task = configs["experiment"]["execution"]["max_retries"] + 1
    largest = max(
        (len(task.extraction_input.op_text) + len(task.extraction_input.reply_text) for task in pending),
        default=0,
    )
    print(f"Largest pending OP and reply — {largest:,} characters")
    print(f"System prompt — {len(artifacts['system_prompt']):,} characters")
    print(f"Requested workers — {args.workers:,}")
    print(f"Maximum pending attempts including retries — {len(pending) * max_attempts_per_task:,}")
    estimate = _historical_cost(pending, models)
    if estimate is None:
        print("Historical cost estimate unavailable for one or more selected models.")
    else:
        print(f"Historical cost estimate — {estimate:.4f} USD at one attempt per pending task")
    if budget.max_attempts is not None:
        print(f"Attempt limit for this invocation — {budget.max_attempts:,}")
    if budget.max_cost is not None:
        print(f"Estimated spending limit — {budget.max_cost} USD, "
              f"{budget.reserve_per_attempt} USD reserved per attempt")
    return 0


def _show_progress(summary):
    cost = "unreported" if summary.known_cost is None else f"{summary.known_cost:.6f} USD"
    latency = summary.average_api_latency_seconds
    latency_text = "unreported" if latency is None else f"{latency:.2f}s"
    accounted = "" if summary.accounted_cost is None else f" | budget accounted {summary.accounted_cost} USD"
    print(
        f"{summary.total_tasks:,}/{summary.planned_tasks:,} processed | "
        f"{summary.successful:,} successful | {summary.failed:,} failed | "
        f"{summary.skipped:,} skipped | {summary.api_attempts:,} attempts ({summary.retries:,} retries) | "
        f"reported cost {cost} | {summary.unknown_cost_attempts:,} unpriced attempts | "
        f"average latency {latency_text}{accounted}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, help="Phase name in experiment.yaml.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect the plan without API requests.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--manifest", type=Path, help="Use an existing task manifest.")
    parser.add_argument("--database", type=Path, help="Override the checkpoint database for this protocol.")
    parser.add_argument("--config-dir", type=Path, default=EXPERIMENT / "config")
    parser.add_argument("--system-prompt", type=Path, help="Override the protocol's system prompt.")
    parser.add_argument("--schema", type=Path, help="Override the protocol's extraction schema.")
    parser.add_argument("--max-attempts", type=int, help="Limit request attempts in this invocation.")
    parser.add_argument("--max-cost", type=_parse_decimal, help="Estimated spending limit in USD for this invocation.")
    parser.add_argument("--reserve-per-attempt", type=_parse_decimal, help="USD reservation for each possible attempt.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be a positive integer.")
    if not args.dry_run and args.max_attempts is None and args.max_cost is None:
        parser.error("Supply --max-attempts or --max-cost for a live run.")

    try:
        budget = BatchBudget(args.max_attempts, args.max_cost, args.reserve_per_attempt)
        configs = load_configs(args.config_dir)
        validate_configs(configs)
        if args.phase not in configs["experiment"]["phases"]:
            raise ValueError(f"Unknown experiment phase {args.phase!r}.")
        execution = configs["experiment"]["execution"]
        revised_protocol = execution.get("validation_version") == 2
        resume = args.resume
        if resume is None:
            resume = execution["resume_from_checkpoint"]
        prompt_name = "system_v3.txt" if revised_protocol else "system_v2.txt"
        schema_name = "extraction_v3.json" if revised_protocol else "extraction.json"
        prompt_path = args.system_prompt or EXPERIMENT / "prompts" / prompt_name
        schema_path = args.schema or EXPERIMENT / "schemas" / schema_name
        artifacts = {
            "system_prompt": prompt_path.read_text(encoding="utf-8"),
            "schema": json.loads(schema_path.read_text(encoding="utf-8")),
        }
        protocol_tag = hash_payload(artifact_hashes(configs, **artifacts))[:16] if revised_protocol else None
        if args.database is None:
            filename = f"extractions-{protocol_tag}.sqlite3" if protocol_tag else "extractions.sqlite3"
            args.database = EXPERIMENT / "data" / "results" / filename
        with TemporaryDirectory() as scratch:
            manifest = _manifest_path(args, configs, artifacts, Path(scratch), protocol_tag)
            tasks = load_task_manifest(manifest, configs, expected_phase=args.phase, **artifacts)
            if args.dry_run:
                return _dry_run(args, tasks, configs, artifacts, budget, resume)

        client = ExtractionClient(configs, schema=artifacts["schema"])
        extractor = ArgumentativeExtractor(configs, client=client, **artifacts)
        runner = ExperimentRunner(extractor, ExtractionStore(args.database), resume=resume)
        summary = run_batch(tasks, runner, workers=args.workers, budget=budget, on_progress=_show_progress)
        if summary.stop_reason is not None:
            print(f"Stopped at the {summary.stop_reason} with "
                  f"{summary.planned_tasks - summary.total_tasks:,} tasks still to process.")
        if summary.accounted_cost is not None:
            print(f"Accounted cost including reservations for unpriced attempts — {summary.accounted_cost} USD")
        return int(bool(summary.stop_reason or summary.failed))
    except KeyboardInterrupt:
        print("Experiment interrupted. Saved results are available for resume.", file=sys.stderr)
        return 130
    except (KeyError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"Experiment stopped — {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
