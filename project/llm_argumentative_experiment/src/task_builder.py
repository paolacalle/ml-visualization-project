"""Plan extraction tasks from prepared replies and the experiment configuration."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from config_validator import validate_experiment, validate_models
from extractor import ExtractionInput


@dataclass(frozen=True)
class ExtractionTask:
    """The arguments required by ExperimentRunner.run_one()."""

    extraction_input: ExtractionInput
    model_name: str
    phase: str
    run_number: int


def _input_key(extraction_input: ExtractionInput) -> tuple[str, str]:
    if not isinstance(extraction_input, ExtractionInput):
        raise TypeError("Expected a prepared ExtractionInput.")
    return extraction_input.discussion_id, extraction_input.reply_id


def runs_per_model(experiment: dict, phase: str) -> dict[str, int]:
    phases = experiment["phases"]
    if not isinstance(phase, str) or phase not in phases:
        raise ValueError(f"Unknown experiment phase: {phase!r}.")
    runs = phases[phase]["runs_per_model"]
    return runs if isinstance(runs, dict) else {name: runs for name in experiment["extraction"]["models"]}


def build_tasks(
    inputs: Iterable[ExtractionInput], configs: dict, phase: str
) -> list[ExtractionTask]:
    """Expand each unique input by configured model and one-based run number.

    Order tasks by discussion and reply ID, then by model order in the
    configuration and ascending run number.
    """
    validate_models(configs)
    validate_experiment(configs)
    experiment = configs["experiment"]
    runs = runs_per_model(experiment, phase)
    models = experiment["extraction"]["models"]

    by_key = {}
    for extraction_input in inputs:
        key = _input_key(extraction_input)
        if key in by_key:
            raise ValueError(f"Duplicate extraction input for discussion and reply {key!r}.")
        by_key[key] = extraction_input

    return [
        ExtractionTask(by_key[key], model_name, phase, run_number)
        for key in sorted(by_key)
        for model_name in models
        for run_number in range(1, runs[model_name] + 1)
    ]


def validate_tasks(tasks: Iterable[ExtractionTask], configs: dict) -> None:
    """Check that task combinations are unique and allowed by the configuration."""
    validate_models(configs)
    validate_experiment(configs)
    experiment = configs["experiment"]
    models = experiment["extraction"]["models"]
    seen = set()

    for task in tasks:
        input_key = _input_key(task.extraction_input)
        if task.model_name not in models:
            raise ValueError(f"Model is not selected for extraction: {task.model_name!r}.")
        runs = runs_per_model(experiment, task.phase)[task.model_name]
        if type(task.run_number) is not int or not 1 <= task.run_number <= runs:
            raise ValueError(
                f"{task.phase}: run number must be an integer between 1 and {runs}."
            )
        key = (*input_key, task.model_name, task.phase, task.run_number)
        if key in seen:
            raise ValueError(f"Duplicate extraction task: {key!r}.")
        seen.add(key)


def summarize_tasks(tasks: Iterable[ExtractionTask]) -> dict:
    """Count planned tasks by model and run number."""
    by_model = Counter()
    by_run = Counter()
    for task in tasks:
        by_model[task.model_name] += 1
        by_run[task.run_number] += 1
    return {
        "total_tasks": sum(by_model.values()),
        "tasks_by_model": dict(by_model),
        "tasks_by_run_number": dict(by_run),
    }
