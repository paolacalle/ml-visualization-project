"""Offline regression tests for global full-workload controls."""

import io
import json
import sys
import unittest
from collections import Counter
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_full_training as controller
from extractor import ArgumentativeExtractor, ExtractionInput
from prepare_full_training import identity, load_protocol
from storage import ExtractionStore
from task_builder import build_tasks
from task_manifest import artifact_hashes
from test_batch_runner import mock_extraction


class FullTrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        self.store = ExtractionStore(self.output / "results.sqlite3")
        with closing(self.store.connect()) as connection, connection:
            connection.execute("CREATE TABLE pilot_reuse (extraction_id TEXT PRIMARY KEY)")
        self.configs, self.artifacts = load_protocol(ROOT)
        self.client = Mock()
        self.client.extract.side_effect = self.response
        self.extractor = ArgumentativeExtractor(self.configs, client=self.client, **self.artifacts)

    def response(self, **request):
        provider, model_id = controller.ROUTES[request["model_name"]]
        return {
            **mock_extraction(schema=self.artifacts["schema"], **request),
            "provider": provider, "returned_model": model_id,
            "usage": {"cost": 0.001}, "latency_seconds": 0.01,
        }

    def task_ids(self, count):
        inputs = [ExtractionInput(f"r{i}", f"d{i:04}", "OP", "Reply.") for i in range(count)]
        tasks = build_tasks(inputs, self.configs, "full")
        hashes = artifact_hashes(self.configs, **self.artifacts)
        return {identity(task, hashes): task for task in tasks}

    def test_worker_stages_and_attempt_limit_share_one_budget(self):
        ids = self.task_ids(115)
        with (
            patch.object(controller, "ArgumentativeExtractor", return_value=self.extractor),
            patch.object(controller, "ATTEMPT_CAP", 410),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(controller.execute(self.output, self.configs, self.artifacts, ids), 1)
            self.assertEqual(self.client.extract.call_count, 407)
            self.assertEqual(controller.execute(self.output, self.configs, self.artifacts, ids), 1)
            self.assertEqual(self.client.extract.call_count, 407)
        summary = json.loads((self.output / "execution_summary.json").read_text())
        self.assertEqual([wave["workers"] for wave in summary["waves"]], [25, 40, 50])
        self.assertEqual(summary["live_tasks"], 407)
        self.assertEqual(summary["reported_usd"], "0.407")
        self.assertEqual(summary["state"], "global budget stop")

    def test_cost_guard_and_unpriced_interruption_reservations(self):
        with closing(self.store.connect()) as connection, connection:
            controller.ledger(connection)
            connection.execute("""
                INSERT INTO full_waves(started_utc,workers,planned,prior_live_tasks,state)
                VALUES ('now',25,200,0,'running')
            """)
            controller.recover_interrupted(connection, 4)
            controller.recover_interrupted(connection, 4)
            ledger = controller.usage(connection)
        self.assertEqual(ledger["accounted_attempts"], 100)
        self.assertEqual(str(ledger["accounted_usd"]), "0.500")

        ids = self.task_ids(4)
        with (
            patch.object(controller, "ArgumentativeExtractor", return_value=self.extractor),
            patch.object(controller, "COST_CAP", controller.Decimal("0.525")),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(controller.execute(self.output, self.configs, self.artifacts, ids), 1)
        self.assertEqual(self.client.extract.call_count, 6)

    def test_provider_pressure_and_sqlite_contention_reduce_concurrency(self):
        data = {
            "models": {"gemini": Counter(attempts=120, rate_limits=2)},
            "checkpoint_p95_seconds": 0.01, "checkpoints_over_one_second": 0,
        }
        self.assertEqual(controller.worker_decision(50, data)[0], 40)
        data["models"] = {"gemini": Counter(attempts=120)}
        data["checkpoint_p95_seconds"] = 0.65
        self.assertEqual(controller.worker_decision(40, data)[0], 25)
        data["checkpoint_p95_seconds"] = 0.01
        self.assertEqual(controller.worker_decision(25, data)[0], 40)

    def test_account_key_limit_stops_dispatch_and_preserves_requeued_attempts(self):
        class KeyLimit(Exception):
            status_code = 403

        def reject(**request):
            raise KeyLimit("Key limit exceeded (total limit).")

        self.client.extract.side_effect = reject
        ids = self.task_ids(70)
        with (
            patch.object(controller, "ArgumentativeExtractor", return_value=self.extractor),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(controller.execute(self.output, self.configs, self.artifacts, ids), 3)
        attempts = self.client.extract.call_count
        self.assertGreater(attempts, 0)
        self.assertLessEqual(attempts, 25)
        with closing(self.store.connect()) as connection:
            self.assertEqual(controller.usage(connection)["live_tasks"], attempts)
        self.assertEqual(controller.archive_key_limit(self.output), attempts)
        self.assertEqual(controller.archive_key_limit(self.output), 0)
        with closing(self.store.connect()) as connection:
            totals = controller.usage(connection)
            self.assertEqual(totals["live_tasks"], 0)
            self.assertEqual(totals["live_attempts"], attempts)
            self.assertEqual(totals["account_blocked_checkpoints"], attempts)
            self.assertEqual(totals["unbilled_key_limit_rejections"], attempts)
            self.assertEqual(totals["accounted_usd"], controller.RESERVE * totals["interrupted_attempt_reserve"])
            rows = connection.execute("SELECT row_json FROM account_blocked_attempts").fetchall()
            self.assertEqual(len(rows), attempts)
            self.assertTrue(all("Key limit exceeded" in row[0] for row in rows))
