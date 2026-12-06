import json
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from client import ExtractionClient
from config_loader import load_configs
from extractor import ArgumentativeExtractor, ExtractionInput
from runner import ExperimentRunner
from storage import ExtractionStore
from task_builder import build_tasks, summarize_tasks, validate_tasks


class TaskBuilderTests(unittest.TestCase):
    def setUp(self):
        self.configs = load_configs(ROOT / "config")
        self.inputs = [
            ExtractionInput(reply_id="r1", discussion_id="d2", op_text="OP 2", reply_text="Reply 1"),
            ExtractionInput(reply_id="r2", discussion_id="d1", op_text="OP 1", reply_text="Reply 2"),
        ]

    def test_builds_all_model_and_run_combinations_for_each_phase(self):
        expected = {"smoke_test": {"gpt": 1, "gemini": 1},
                    "pilot": {"gpt": 7, "gemini": 7},
                    "full": {"gpt": 1, "gemini": 3}}
        for phase, runs in expected.items():
            with self.subTest(phase=phase):
                tasks = build_tasks(self.inputs, self.configs, phase)
                self.assertEqual(len(tasks), len(self.inputs) * sum(runs.values()))
                self.assertEqual(
                    {(task.extraction_input, task.model_name, task.phase, task.run_number)
                     for task in tasks},
                    {(item, model, phase, number)
                     for item in self.inputs
                     for model in ("gpt", "gemini")
                     for number in range(1, runs[model] + 1)},
                )
                validate_tasks(tasks, self.configs)

    def test_order_is_stable_and_follows_model_configuration(self):
        experiment = self.configs["experiment"]
        experiment["extraction"]["models"] = ["gpt", "gemini"]
        experiment["phases"]["pilot"]["runs_per_model"] = 2
        self.configs["models"]["models"]["unselected"] = {"enabled": True, "model_id": "test/other"}
        tasks = build_tasks(self.inputs, self.configs, "pilot")
        self.assertEqual(tasks, build_tasks(reversed(self.inputs), self.configs, "pilot"))
        self.assertEqual(
            [(task.extraction_input.discussion_id, task.model_name, task.run_number)
             for task in tasks],
            [
                ("d1", "gpt", 1), ("d1", "gpt", 2), ("d1", "gemini", 1), ("d1", "gemini", 2),
                ("d2", "gpt", 1), ("d2", "gpt", 2), ("d2", "gemini", 1), ("d2", "gemini", 2),
            ],
        )

    def test_rejects_duplicate_input_keys(self):
        first = self.inputs[0]
        for duplicate in (first, replace(first, reply_text="Different text")):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(
                ValueError, "Duplicate extraction input"
            ):
                build_tasks([first, duplicate], self.configs, "smoke_test")

    def test_rejects_unknown_phase_and_invalid_config(self):
        with self.assertRaisesRegex(ValueError, "Unknown experiment phase"):
            build_tasks(self.inputs, self.configs, "unknown")
        disabled = deepcopy(self.configs)
        disabled["experiment"]["extraction"]["models"] = ["gpt", "qwen"]
        with self.assertRaisesRegex(ValueError, "model is disabled: qwen"):
            build_tasks(self.inputs, disabled, "smoke_test")
        bad_runs = deepcopy(self.configs)
        bad_runs["experiment"]["phases"]["smoke_test"]["runs_per_model"] = 0
        with self.assertRaisesRegex(ValueError, "Invalid number of runs"):
            build_tasks(self.inputs, bad_runs, "smoke_test")
        duplicate_models = deepcopy(self.configs)
        duplicate_models["experiment"]["extraction"]["models"] = ["gpt", "gpt"]
        with self.assertRaisesRegex(ValueError, "Duplicate experiment model"):
            build_tasks(self.inputs, duplicate_models, "smoke_test")

    def test_validates_prebuilt_tasks(self):
        task = build_tasks(self.inputs, self.configs, "smoke_test")[0]
        for change, error in (
            ({"phase": "unknown"}, "Unknown experiment phase"),
            ({"model_name": "unknown"}, "Model is not selected"),
            ({"run_number": 0}, "run number"),
            ({"run_number": 2}, "run number"),
            ({"run_number": True}, "run number"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                validate_tasks([replace(task, **change)], self.configs)
        with self.assertRaisesRegex(ValueError, "Duplicate extraction task"):
            validate_tasks([task, task], self.configs)

    def test_summarizes_planned_work(self):
        tasks = build_tasks(self.inputs, self.configs, "full")
        self.assertEqual(summarize_tasks(iter(tasks)), {
            "total_tasks": 8,
            "tasks_by_model": {"gpt": 2, "gemini": 6},
            "tasks_by_run_number": {1: 4, 2: 2, 3: 2},
        })
        self.assertEqual(summarize_tasks(build_tasks([], self.configs, "full")), {
            "total_tasks": 0,
            "tasks_by_model": {},
            "tasks_by_run_number": {},
        })

    def test_generated_task_runs_and_resumes_with_mock_client(self):
        schema = json.loads((ROOT / "schemas" / "extraction.json").read_text())
        fixture = ROOT / "experiments" / "connection_test" / "qwen_v2.json"
        response = json.loads(fixture.read_text())
        nodes = json.loads(response["content"])["nodes"]
        extraction_input = ExtractionInput(
            reply_id="r1",
            discussion_id="d1",
            op_text="\n\n".join(node["text"] for node in nodes if node["source"] == "op"),
            reply_text="\n\n".join(node["text"] for node in nodes if node["source"] == "reply"),
        )
        task = build_tasks([extraction_input], self.configs, "smoke_test")[0]
        client = Mock(spec=ExtractionClient)
        client.extract.return_value = response
        extractor = ArgumentativeExtractor(self.configs, schema, "Offline test.", client=client)

        with TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            runner = ExperimentRunner(extractor, ExtractionStore(database))
            outcome = runner.run_one(**vars(task))
            self.assertTrue(outcome.is_successful, outcome.result.get("error"))
            self.assertFalse(outcome.skipped)
            self.assertEqual(outcome.result["model_name"], task.model_name)
            self.assertEqual(outcome.result["phase"], task.phase)
            self.assertEqual(outcome.result["run_number"], task.run_number)

            resumed = ExperimentRunner(extractor, ExtractionStore(database))
            checkpoint = resumed.run_one(**vars(task))
            self.assertEqual(checkpoint.extraction_id, outcome.extraction_id)
            self.assertTrue(checkpoint.skipped)
            self.assertTrue(checkpoint.is_successful)
            client.extract.assert_called_once()


if __name__ == "__main__":
    unittest.main()
