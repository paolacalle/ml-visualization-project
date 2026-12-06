"""Execute a verified task plan with a bounded number of workers."""

import sqlite3
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from budget import BatchBudget
from runner import ExperimentRunner, RunOutcome
from task_builder import ExtractionTask, validate_tasks
from task_manifest import load_task_manifest


@dataclass
class BatchSummary:
    """Batch progress, with attempt metrics for tasks executed in this invocation."""

    executed_by_status: dict[str, int]
    skipped_by_status: dict[str, int]
    planned_tasks: int = 0
    api_attempts: int = 0
    retries: int = 0
    known_cost: float | None = None
    unknown_cost_attempts: int = 0
    timed_api_attempts: int = 0
    total_api_latency_seconds: float | None = None
    elapsed_seconds: float = 0.0
    accounted_cost: Decimal | None = None
    stop_reason: str | None = None

    @property
    def executed(self) -> int:
        return sum(self.executed_by_status.values())

    @property
    def skipped(self) -> int:
        return sum(self.skipped_by_status.values())

    @property
    def total_tasks(self) -> int:
        return self.executed + self.skipped

    @property
    def successful(self) -> int:
        return self.executed_by_status.get("success", 0) + self.skipped_by_status.get("success", 0)

    @property
    def failed(self) -> int:
        return self.total_tasks - self.successful

    @property
    def average_api_latency_seconds(self) -> float | None:
        if self.total_api_latency_seconds is None or not self.timed_api_attempts:
            return None
        return self.total_api_latency_seconds / self.timed_api_attempts

    def _record(self, outcome: RunOutcome) -> None:
        result = outcome.result
        counts = self.skipped_by_status if outcome.skipped else self.executed_by_status
        status = result["status"]
        counts[status] = counts.get(status, 0) + 1
        if outcome.skipped:
            return

        attempts = result["attempt_count"]
        self.api_attempts += attempts
        self.retries += max(0, attempts - 1)
        self.unknown_cost_attempts += result["unknown_cost_attempt_count"]
        cost = result["total_cost"]
        if cost is not None:
            self.known_cost = (self.known_cost or 0.0) + cost

        latency = result["total_api_latency_seconds"]
        if latency is not None:
            self.total_api_latency_seconds = (self.total_api_latency_seconds or 0.0) + latency
            self.timed_api_attempts += sum(
                (attempt["response"] or {}).get("latency_seconds") is not None
                for attempt in result["attempts"]
            )

    def _snapshot(self) -> "BatchSummary":
        return replace(
            self,
            executed_by_status=self.executed_by_status.copy(),
            skipped_by_status=self.skipped_by_status.copy(),
        )


@contextmanager
def _exclusive_batch(database_path: Path):
    database_path = database_path.resolve()
    lock_path = database_path.with_name(f"{database_path.name}.batch-lock.sqlite3")
    # Keep this transaction on a separate SQLite file so workers can commit results.
    with closing(sqlite3.connect(lock_path, timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            raise RuntimeError(f"A batch is already running for {database_path}.") from error
        yield


def _run_task(task: ExtractionTask, runner: ExperimentRunner) -> RunOutcome:
    return runner.run_one(
        extraction_input=task.extraction_input,
        model_name=task.model_name,
        phase=task.phase,
        run_number=task.run_number,
    )


def _outcomes(
    tasks: Iterable[ExtractionTask],
    runner: ExperimentRunner,
    workers: int,
    summary: BatchSummary,
    budget: BatchBudget | None,
) -> Iterator[RunOutcome]:
    remaining = iter(tasks)
    task = next(remaining, None)
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    pending = set()
    attempts_per_task = runner.extractor.max_retries + 1
    try:
        while task is not None or pending:
            while task is not None and len(pending) < workers:
                if budget is not None:
                    checkpoint = runner.find_checkpoint(**vars(task))
                    if checkpoint is not None:
                        yield checkpoint
                        task = next(remaining, None)
                        continue
                    limit = budget.blocking_limit(
                        attempts=summary.api_attempts,
                        accounted_cost=summary.accounted_cost or Decimal(0),
                        reserved_attempts=(len(pending) + 1) * attempts_per_task,
                    )
                    if limit:
                        if pending:
                            # An in-flight task can return some of its unused allowance.
                            break
                        summary.stop_reason = limit
                        return
                if pool is None:
                    yield _run_task(task, runner)
                else:
                    pending.add(pool.submit(_run_task, task, runner))
                task = next(remaining, None)
            if pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    yield future.result()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def run_batch(
    tasks: Iterable[ExtractionTask],
    runner: ExperimentRunner,
    *,
    workers: int = 1,
    on_progress: Callable[[BatchSummary], None] | None = None,
    budget: BatchBudget | None = None,
) -> BatchSummary:
    """Execute the plan and optionally report progress at start and after each outcome.

    Notifications run on the calling thread. Attempt metrics become available
    once a task has finished and its result has been saved.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer.")
    tasks = tuple(tasks)
    validate_tasks(tasks, runner.extractor.configs)
    workers = min(workers, max(1, len(tasks)))
    summary = BatchSummary({}, {}, planned_tasks=len(tasks))
    if budget is not None and budget.max_cost is not None:
        summary.accounted_cost = Decimal(0)
    with (
        _exclusive_batch(runner.store.database_path),
        closing(_outcomes(tasks, runner, workers, summary, budget)) as outcomes,
    ):
        started = perf_counter()
        if on_progress is not None:
            on_progress(summary._snapshot())
        for outcome in outcomes:
            summary._record(outcome)
            if budget is not None and summary.accounted_cost is not None and not outcome.skipped:
                summary.accounted_cost += budget.account(outcome.result["attempts"])
            summary.elapsed_seconds = perf_counter() - started
            if on_progress is not None:
                on_progress(summary._snapshot())
        if summary.stop_reason is not None:
            summary.elapsed_seconds = perf_counter() - started
            if on_progress is not None:
                on_progress(summary._snapshot())
    return summary


def run_task_manifest(
    path: str | Path,
    runner: ExperimentRunner,
    *,
    expected_phase: str | None = None,
    workers: int = 1,
    on_progress: Callable[[BatchSummary], None] | None = None,
    budget: BatchBudget | None = None,
) -> BatchSummary:
    """Verify the saved plan against the active extractor before running any task."""
    extractor = runner.extractor
    tasks = load_task_manifest(
        path,
        extractor.configs,
        system_prompt=extractor.system_prompt,
        schema=extractor.schema,
        expected_phase=expected_phase,
    )
    return run_batch(tasks, runner, workers=workers, on_progress=on_progress, budget=budget)
