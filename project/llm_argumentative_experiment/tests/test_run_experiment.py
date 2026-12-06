import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_experiment
from client import build_generation_schema
from config_loader import load_configs
from storage import ExtractionStore
from task_manifest import build_task_manifest, save_task_manifest
from test_batch_runner import mock_extraction


class ExperimentCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.manifest = directory / "task_manifest.parquet"
        self.database = directory / "results.sqlite3"
        self.schema = json.loads((ROOT / "schemas" / "extraction_v3.json").read_text(encoding="utf-8"))
        prompt = (ROOT / "prompts" / "system_v3.txt").read_text(encoding="utf-8")
        inputs = directory / "extraction_inputs.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"discussion_id": "d1", "reply_id": "r1", "op_text": "Title\n\nBody", "reply_text": "Reply one."},
            {"discussion_id": "d2", "reply_id": "r2", "op_text": "Second OP", "reply_text": "Reply two."},
        ]), inputs)
        manifest = build_task_manifest(
            inputs, load_configs(ROOT / "config"), "smoke_test", system_prompt=prompt, schema=self.schema
        )
        save_task_manifest(manifest, self.manifest)
        self.arguments = [
            "--phase", "smoke_test", "--manifest", str(self.manifest), "--database", str(self.database),
        ]
        self.transport = Mock()
        self.transport.chat.completions.create.side_effect = self.mock_completion

    def mock_completion(self, **request):
        response = mock_extraction(
            schema=self.schema,
            user_prompt=request["messages"][1]["content"],
            system_prompt=request["messages"][0]["content"],
            model_name=request["model"],
        )
        return SimpleNamespace(
            id="offline",
            model=request["model"],
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=response["content"]))],
            model_dump=lambda: {"provider": "offline", "usage": {"cost": 0.001}},
        )

    def invoke(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            patch("client.OpenAI", return_value=self.transport),
            patch("client.load_dotenv"),
            patch.dict("os.environ", {"OPENROUTER_API_KEY": "offline-placeholder"}),
        ):
            status = run_experiment.main([*self.arguments, *arguments])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_works_without_creating_a_client_or_checkpoint_database(self):
        with patch.object(run_experiment, "ExtractionClient", side_effect=AssertionError):
            status, stdout, stderr = self.invoke("--dry-run", "--workers", "2")
        self.assertEqual(status, 0, stderr)
        self.assertIn("4 planned tasks, 4 pending", stdout)
        self.assertIn("16", stdout)
        self.assertIn("Historical cost estimate", stdout)
        self.assertFalse(self.database.exists())

    def test_default_dry_run_uses_the_active_protocol_alongside_a_legacy_manifest(self):
        manifests = self.manifest.parent / "manifests"
        phase = manifests / "smoke_test"
        phase.mkdir(parents=True)
        shutil.copyfile(self.manifest.parent / "extraction_inputs.parquet", phase / "extraction_inputs.parquet")
        legacy = phase / "task_manifest.parquet"
        legacy.write_bytes(b"legacy manifest")
        with (
            patch.object(run_experiment, "DEFAULT_MANIFESTS", manifests),
            patch.object(run_experiment, "ExtractionClient", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as output,
        ):
            status = run_experiment.main(["--phase", "smoke_test", "--dry-run"])
        self.assertEqual(status, 0)
        self.assertIn("gpt (openai/gpt-5-nano)", output.getvalue())
        self.assertIn("gemini (google/gemini-2.5-flash-lite)", output.getvalue())
        self.assertEqual(legacy.read_bytes(), b"legacy manifest")
        self.assertEqual(len(list(phase.glob("*.parquet"))), 2)

    def test_cli_executes_with_the_pinned_schema_and_resumes(self):
        status, stdout, stderr = self.invoke("--workers", "2", "--resume", "--max-attempts", "16")
        self.assertEqual(status, 0, stderr)
        self.assertIn("4/4 processed | 4 successful", stdout)
        self.assertEqual(self.transport.chat.completions.create.call_count, 4)

        requests = [call.kwargs for call in self.transport.chat.completions.create.call_args_list]
        self.assertCountEqual(
            [request["model"] for request in requests],
            ["openai/gpt-5-nano"] * 2 + ["google/gemini-2.5-flash-lite"] * 2,
        )
        for request in requests:
            self.assertEqual(
                request["response_format"]["json_schema"]["schema"], build_generation_schema(self.schema)
            )

        original = self.database.read_bytes()
        status, stdout, stderr = self.invoke("--dry-run")
        self.assertEqual(status, 0, stderr)
        self.assertIn("4 planned tasks, 0 pending", stdout)
        self.assertEqual(self.database.read_bytes(), original)
        self.transport.chat.completions.create.reset_mock()
        status, stdout, stderr = self.invoke("--resume", "--max-attempts", "4")
        self.assertEqual(status, 0, stderr)
        self.assertIn("4 skipped | 0 attempts", stdout)
        self.transport.chat.completions.create.assert_not_called()
        status, _, stderr = self.invoke("--no-resume", "--max-attempts", "4")
        self.assertEqual(status, 2)
        self.assertIn("Extraction already exists", stderr)

    def test_cli_stops_at_a_budget_and_can_finish_the_same_plan_later(self):
        status, stdout, stderr = self.invoke("--workers", "3", "--max-attempts", "4")
        self.assertEqual(status, 1, stderr)
        self.assertIn("Stopped at the attempt limit with 3 tasks still to process", stdout)
        self.transport.chat.completions.create.assert_called_once()
        self.assertEqual(sum(row["extraction_count"] for row in ExtractionStore(self.database).get_summary()), 1)

        self.transport.chat.completions.create.reset_mock()
        status, stdout, stderr = self.invoke("--resume", "--workers", "3", "--max-attempts", "16")
        self.assertEqual(status, 0, stderr)
        self.assertIn("4/4 processed | 4 successful | 0 failed | 1 skipped | 3 attempts", stdout)
        self.assertEqual(self.transport.chat.completions.create.call_count, 3)

    def test_live_command_requires_a_budget_before_creating_a_client(self):
        with patch.object(run_experiment, "ExtractionClient", side_effect=AssertionError):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                run_experiment.main(self.arguments)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.database.exists())

    def test_interrupted_command_leaves_a_checkpoint_for_resume(self):
        completion = self.transport.chat.completions.create

        def interrupt_second(**request):
            if completion.call_count == 2:
                raise KeyboardInterrupt
            return self.mock_completion(**request)

        completion.side_effect = interrupt_second
        status, _, stderr = self.invoke("--max-attempts", "16")
        self.assertEqual(status, 130)
        self.assertIn("interrupted", stderr)
        self.assertEqual(sum(row["extraction_count"] for row in ExtractionStore(self.database).get_summary()), 1)

        completion.reset_mock()
        completion.side_effect = self.mock_completion
        status, stdout, stderr = self.invoke("--resume", "--max-attempts", "16")
        self.assertEqual(status, 0, stderr)
        self.assertIn("1 skipped | 3 attempts", stdout)
        self.assertEqual(completion.call_count, 3)


if __name__ == "__main__":
    unittest.main()
