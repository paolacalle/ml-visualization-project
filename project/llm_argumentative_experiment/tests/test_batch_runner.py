import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batch_runner import run_batch, run_task_manifest
from budget import BatchBudget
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

    def test_reports_attempts_cost_and_latency_without_counting_checkpoint_traffic(self):
        runner, client = self.make_runner()
        client.extract.side_effect = lambda **request: {
            **self.success(**request), "usage": {"cost": 8.0}, "latency_seconds": 10.0,
        }
        run_batch(self.tasks[:1], runner)

        runner, client = self.make_runner()

        def scripted_extract(**request):
            match client.extract.call_count:
                case 1:
                    raise TimeoutError("Offline timeout")
                case 2:
                    return {
                        "finish_reason": "stop", "content": "{",
                        "usage": {"cost": 0.02}, "latency_seconds": 0.25,
                    }
                case 3:
                    return {
                        **self.success(**request), "usage": {"cost": 0.03}, "latency_seconds": 0.5,
                    }
                case 4:
                    raise RuntimeError("Offline terminal failure")
                case 5:
                    return {
                        **self.success(**request), "usage": {"cost": 0.0}, "latency_seconds": 0.125,
                    }
            self.fail("Unexpected extra mock request")

        client.extract.side_effect = scripted_extract
        progress = []
        summary = run_task_manifest(self.manifest, runner, on_progress=progress.append)

        self.assertEqual([snapshot.total_tasks for snapshot in progress], [0, 1, 2, 3, 4])
        self.assertTrue(all(snapshot.planned_tasks == 4 for snapshot in progress))
        self.assertEqual([snapshot.api_attempts for snapshot in progress], [0, 0, 3, 4, 5])
        self.assertEqual([snapshot.retries for snapshot in progress], [0, 0, 2, 2, 2])
        self.assertIsNone(progress[1].known_cost)
        self.assertIsNone(progress[1].average_api_latency_seconds)
        self.assertEqual(summary.executed_by_status, {"success": 2, "api_failed": 1})
        self.assertEqual(summary.skipped_by_status, {"success": 1})
        self.assertEqual((summary.successful, summary.failed), (3, 1))
        self.assertEqual(summary.api_attempts, client.extract.call_count)
        self.assertEqual(summary.unknown_cost_attempts, 2)
        self.assertAlmostEqual(summary.known_cost, 0.05)
        self.assertEqual(summary.timed_api_attempts, 3)
        self.assertAlmostEqual(summary.total_api_latency_seconds, 0.875)
        self.assertAlmostEqual(summary.average_api_latency_seconds, 0.875 / 3)
        self.assertGreater(summary.elapsed_seconds, 0)
        self.assertEqual(progress[-1], summary)

    def test_distinguishes_a_reported_zero_cost_from_missing_cost(self):
        runner, _ = self.make_runner()
        unknown = run_batch(self.tasks[:1], runner)
        self.assertIsNone(unknown.known_cost)
        self.assertEqual(unknown.unknown_cost_attempts, 1)

        runner, client = self.make_runner()
        client.extract.side_effect = lambda **request: {**self.success(**request), "usage": {"cost": 0.0}}
        free = run_batch(self.tasks[1:2], runner)
        self.assertEqual(free.known_cost, 0.0)
        self.assertEqual(free.unknown_cost_attempts, 0)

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

    def test_caps_parallel_work_and_saves_every_task(self):
        runner, client = self.make_runner()
        gate = Barrier(2, timeout=5)
        lock = Lock()
        active = peak = 0

        def tracked_extract(**request):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                gate.wait()
                return self.success(**request)
            finally:
                with lock:
                    active -= 1

        client.extract.side_effect = tracked_extract
        progress = []
        summary = run_task_manifest(self.manifest, runner, workers=2, on_progress=progress.append)
        self.assertEqual(peak, 2)
        self.assertEqual(summary.executed_by_status, {"success": 4})
        self.assertEqual([snapshot.api_attempts for snapshot in progress], [0, 1, 2, 3, 4])
        self.assertEqual(sum(row["extraction_count"] for row in runner.store.get_summary()), 4)

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted, workers=2)
        self.assertEqual(summary.skipped_by_status, {"success": 4})
        self.assertEqual(summary.api_attempts, 0)
        self.assertIsNone(summary.known_cost)
        fresh_client.extract.assert_not_called()

    def test_rejects_an_overlapping_batch_before_it_calls_the_client(self):
        runner, client = self.make_runner()
        competing, competing_client = self.make_runner()
        started = Event()
        release = Event()

        def held_extract(**request):
            started.set()
            if not release.wait(timeout=10):
                raise RuntimeError("Timed out waiting to finish the test batch.")
            return self.success(**request)

        client.extract.side_effect = held_extract
        with ThreadPoolExecutor(max_workers=1) as background:
            first = background.submit(run_task_manifest, self.manifest, runner, workers=2)
            try:
                self.assertTrue(started.wait(timeout=5))
                with self.assertRaisesRegex(RuntimeError, "A batch is already running"):
                    run_task_manifest(self.manifest, competing, workers=2)
                competing_client.extract.assert_not_called()
            finally:
                release.set()
            self.assertEqual(first.result(timeout=10).executed_by_status, {"success": 4})

        summary = run_task_manifest(self.manifest, competing, workers=2)
        self.assertEqual(summary.skipped, 4)
        competing_client.extract.assert_not_called()

    def test_parallel_interruption_stops_dispatch_and_releases_the_batch(self):
        runner, client = self.make_runner()
        gate = Barrier(2, timeout=5)

        def interrupt(**request):
            gate.wait()
            raise KeyboardInterrupt

        client.extract.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            run_task_manifest(self.manifest, runner, workers=2)
        self.assertEqual(client.extract.call_count, 2)
        self.assertEqual(runner.store.get_summary(), [])

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted, workers=2)
        self.assertEqual(summary.executed_by_status, {"success": 4})
        self.assertEqual(fresh_client.extract.call_count, 4)

    def test_rejects_invalid_worker_counts(self):
        runner, client = self.make_runner()
        for workers in (0, -1, True, 1.5):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "positive integer"):
                run_batch(self.tasks, runner, workers=workers)
        client.extract.assert_not_called()

    def test_attempt_budget_reserves_retries_and_skips_saved_results_on_resume(self):
        runner, client = self.make_runner()
        client.extract.side_effect = [
            TimeoutError("Offline timeout"),
            *[{"finish_reason": "stop", "content": "{"}] * 3,
        ]
        summary = run_task_manifest(self.manifest, runner, workers=3, budget=BatchBudget(max_attempts=4))
        self.assertEqual(summary.stop_reason, "attempt limit")
        self.assertEqual(summary.executed_by_status, {"validation_failed": 1})
        self.assertEqual((summary.api_attempts, summary.retries), (4, 3))
        self.assertEqual(client.extract.call_count, 4)

        restarted, fresh_client = self.make_runner()
        summary = run_task_manifest(self.manifest, restarted, workers=3, budget=BatchBudget(max_attempts=5))
        self.assertEqual(summary.skipped_by_status, {"validation_failed": 1})
        self.assertEqual(summary.executed_by_status, {"success": 2})
        self.assertEqual(fresh_client.extract.call_count, 2)
        self.assertEqual(summary.stop_reason, "attempt limit")

    def test_cost_budget_keeps_the_reservation_for_missing_cost(self):
        runner, client = self.make_runner()
        snapshots = []
        budget = BatchBudget(max_cost=Decimal("0.50"), reserve_per_attempt=Decimal("0.10"))
        summary = run_task_manifest(
            self.manifest, runner, workers=3, on_progress=snapshots.append, budget=budget,
        )
        self.assertEqual(summary.stop_reason, "estimated spending limit")
        self.assertEqual(summary.executed, 2)
        self.assertEqual(summary.unknown_cost_attempts, 2)
        self.assertEqual(summary.accounted_cost, Decimal("0.20"))
        self.assertIsNone(summary.known_cost)
        self.assertEqual(snapshots[-1], summary)
        self.assertEqual(client.extract.call_count, 2)

    def test_cost_budget_uses_reported_cost_and_stops_after_an_underestimated_charge(self):
        runner, client = self.make_runner()
        client.extract.side_effect = lambda **request: {**self.success(**request), "usage": {"cost": 0.06}}
        budget = BatchBudget(max_cost=Decimal("0.05"), reserve_per_attempt=Decimal("0.01"))
        summary = run_task_manifest(self.manifest, runner, workers=3, budget=budget)
        self.assertEqual(summary.accounted_cost, Decimal("0.06"))
        self.assertEqual(summary.stop_reason, "estimated spending limit")
        client.extract.assert_called_once()

    def test_cost_limit_requires_a_reservation(self):
        with self.assertRaisesRegex(ValueError, "requires a per-attempt cost reservation"):
            BatchBudget(max_cost=Decimal("1"))


if __name__ == "__main__":
    unittest.main()
