import json
import sys
import unittest
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batch_runner import run_batch, run_task_manifest
from client import ExtractionClient
from config_loader import load_configs
from extractor import ArgumentativeExtractor, ExtractionInput
from runner import ExperimentRunner
from storage import ExtractionStore
from task_builder import build_tasks
from task_manifest import build_task_manifest, save_task_manifest


def mock_extraction(*, schema, user_prompt, model_name, system_prompt):
    """Return a valid offline response with a span from the supplied reply."""
    reply = json.loads(user_prompt)["reply"]
    features = schema["properties"]["features"]["properties"]
    return {
        "finish_reason": "stop",
        "content": json.dumps({
            "nodes": [{"local_id": "R1", "source": "reply", "text": reply, "roles": ["claim"]}],
            "edges": [],
            "features": {
                name: {"value": None, "status": "not_applicable", "evidence": []}
                for name in features
            },
        }),
    }


class BatchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.configs = load_configs(ROOT / "config")
        self.schema = json.loads((ROOT / "schemas" / "extraction.json").read_text(encoding="utf-8"))
        self.system_prompt = "Offline batch test."
        self.inputs = [
            ExtractionInput("r1", "d1", "OP title\n\nOP body", "Original first reply."),
            ExtractionInput("r2", "d2", "Second OP", "Second reply with café."),
        ]
        self.tasks = build_tasks(self.inputs, self.configs, "smoke_test")
        self.success = partial(mock_extraction, schema=self.schema)

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.database = directory / "results.sqlite3"
        self.manifest = directory / "task_manifest.parquet"
        inputs_path = directory / "extraction_inputs.parquet"
        pq.write_table(pa.Table.from_pylist([asdict(item) for item in self.inputs]), inputs_path)
        manifest = build_task_manifest(
            inputs_path, self.configs, "smoke_test",
            system_prompt=self.system_prompt, schema=self.schema,
        )
        save_task_manifest(manifest, self.manifest)

    def make_runner(self, *, resume=True, system_prompt=None):
        client = Mock(spec=ExtractionClient)
        client.extract.side_effect = self.success
        extractor = ArgumentativeExtractor(
            self.configs,
            self.schema,
            system_prompt if system_prompt is not None else self.system_prompt,
            client=client,
            sleep_fn=lambda _: None,
        )
        return ExperimentRunner(extractor, ExtractionStore(self.database), resume), client

    def test_runs_manifest_in_order_and_resumes_from_the_same_database(self):
        runner, client = self.make_runner()
        summary = run_task_manifest(self.manifest, runner, expected_phase="smoke_test")
        self.assertEqual(summary.total_tasks, 4)
        self.assertEqual(summary.executed, 4)
        self.assertEqual(summary.executed_by_status, {"success": 4})
        self.assertEqual(summary.skipped, 0)
        self.assertEqual(
            [(call.kwargs["model_name"], json.loads(call.kwargs["user_prompt"])["reply"])
             for call in client.extract.call_args_list],
            [(task.model_name, task.extraction_input.reply_text) for task in self.tasks],
        )

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted, expected_phase="smoke_test")
        self.assertEqual(summary.executed, 0)
        self.assertEqual(summary.skipped_by_status, {"success": 4})
        fresh_client.extract.assert_not_called()

    def test_preserves_a_failed_task_and_continues_with_the_remaining_tasks(self):
        runner, client = self.make_runner()

        def fail_first_attempt(**request):
            if client.extract.call_count == 1:
                raise RuntimeError("Offline provider failure")
            return self.success(**request)

        client.extract.side_effect = fail_first_attempt
        summary = run_batch(iter(self.tasks), runner)
        self.assertEqual(summary.executed_by_status, {"api_failed": 1, "success": 3})
        self.assertEqual(client.extract.call_count, 4)
        first = runner.extractor.initialize_result(**vars(self.tasks[0]))
        record = runner.store.get_result(first.extraction_id)
        self.assertEqual(record["error"]["message"], "Offline provider failure")

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted)
        self.assertEqual(summary.skipped_by_status, {"api_failed": 1, "success": 3})
        self.assertEqual(restarted.store.get_result(first.extraction_id), record)
        fresh_client.extract.assert_not_called()

    def test_resumes_after_an_interruption(self):
        runner, client = self.make_runner()

        def stop_during_second_task(**request):
            if client.extract.call_count == 2:
                raise KeyboardInterrupt
            return self.success(**request)

        client.extract.side_effect = stop_during_second_task
        with self.assertRaises(KeyboardInterrupt):
            run_task_manifest(self.manifest, runner)
        self.assertEqual(sum(row["extraction_count"] for row in runner.store.get_summary()), 1)

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted)
        self.assertEqual(summary.executed_by_status, {"success": 3})
        self.assertEqual(summary.skipped_by_status, {"success": 1})
        self.assertEqual(fresh_client.extract.call_count, 3)
        self.assertEqual(sum(row["extraction_count"] for row in restarted.store.get_summary()), 4)

    def test_rejects_a_manifest_that_does_not_match_the_active_extractor(self):
        runner, client = self.make_runner(system_prompt="Changed prompt.")
        with self.assertRaisesRegex(ValueError, "system_prompt_hash"):
            run_task_manifest(self.manifest, runner)
        client.extract.assert_not_called()
        self.assertEqual(runner.store.get_summary(), [])

    def test_checks_duplicate_tasks_before_starting_the_batch(self):
        runner, client = self.make_runner()
        with self.assertRaisesRegex(ValueError, "Duplicate extraction task"):
            run_batch([*self.tasks, self.tasks[0]], runner)
        client.extract.assert_not_called()
        self.assertEqual(runner.store.get_summary(), [])

    def test_honors_the_runners_resume_setting(self):
        runner, _ = self.make_runner()
        run_batch(self.tasks[:1], runner)
        strict_runner, client = self.make_runner(resume=False)
        with self.assertRaises(FileExistsError):
            run_task_manifest(self.manifest, strict_runner)
        client.extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
