"""Execute a verified task plan sequentially through the existing runner."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from runner import ExperimentRunner
from task_builder import ExtractionTask, validate_tasks
from task_manifest import load_task_manifest


@dataclass
class BatchSummary:
    executed_by_status: dict[str, int]
    skipped_by_status: dict[str, int]

    @property
    def executed(self) -> int:
        return sum(self.executed_by_status.values())

    @property
    def skipped(self) -> int:
        return sum(self.skipped_by_status.values())

    @property
    def total_tasks(self) -> int:
        return self.executed + self.skipped


def run_batch(tasks: Iterable[ExtractionTask], runner: ExperimentRunner) -> BatchSummary:
    """Validate the plan and run tasks in order, counting new and saved outcomes."""
    tasks = tuple(tasks)
    validate_tasks(tasks, runner.extractor.configs)
    executed: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for task in tasks:
        outcome = runner.run_one(
            extraction_input=task.extraction_input,
            model_name=task.model_name,
            phase=task.phase,
            run_number=task.run_number,
        )
        counts = skipped if outcome.skipped else executed
        counts[outcome.result["status"]] += 1
    return BatchSummary(dict(executed), dict(skipped))


def run_task_manifest(
    path: str | Path, runner: ExperimentRunner, *, expected_phase: str | None = None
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
    return run_batch(tasks, runner)
