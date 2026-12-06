import json
import sys
import unittest
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extractor import ArgumentativeExtractor, ExtractionInput
from config_loader import load_configs
from task_builder import build_tasks
from task_manifest import METADATA_KEY, build_task_manifest, load_task_manifest, save_task_manifest


class TaskManifestTests(unittest.TestCase):
    def setUp(self):
        self.configs = load_configs(ROOT / "config")
        self.schema = json.loads((ROOT / "schemas" / "extraction.json").read_text(encoding="utf-8"))
        self.prompt = "Offline manifest test."
        self.inputs = [
            ExtractionInput("r2", "d1", "Title\n\nA body", "  First reply\n"),
            ExtractionInput("r1", "d2", "Another title", "Café reply"),
        ]
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "smoke_test"
        self.directory.mkdir()
        self.inputs_path = self.directory / "extraction_inputs.parquet"
        self.path = self.directory / "task_manifest.parquet"
        self.write_inputs()

    def write_inputs(self):
        pq.write_table(pa.Table.from_pylist([asdict(item) for item in self.inputs]), self.inputs_path)

    def build(self, **overrides):
        options = {"phase": "smoke_test", "system_prompt": self.prompt, "schema": self.schema}
        return build_task_manifest(self.inputs_path, self.configs, **(options | overrides))

    def load(self, **overrides):
        options = {"configs": self.configs, "system_prompt": self.prompt, "schema": self.schema}
        return load_task_manifest(self.path, **(options | overrides))

    def test_round_trip_pins_artifacts_and_keeps_only_task_columns(self):
        save_task_manifest(self.build(), self.path)
        tasks = self.load(expected_phase="smoke_test")
        self.assertEqual(tasks, build_tasks(self.inputs, self.configs, "smoke_test"))
        table = pq.ParquetFile(self.path).read()
        self.assertEqual(table.column_names, [
            "discussion_id", "reply_id", "model_name", "phase", "run_number", "user_prompt_hash",
        ])

        metadata = json.loads(table.schema.metadata[METADATA_KEY])
        self.assertEqual(metadata["inputs_path"], "extraction_inputs.parquet")
        self.assertEqual(metadata["inputs_sha256"], sha256(self.inputs_path.read_bytes()).hexdigest())
        extractor = ArgumentativeExtractor(self.configs, self.schema, self.prompt, client=Mock())
        result = extractor.initialize_result(**vars(tasks[0]))
        self.assertEqual(metadata["config_hash"], result.config_hash)
        self.assertEqual(metadata["system_prompt_hash"], result.prompt_hash)
        self.assertEqual(metadata["schema_hash"], result.schema_hash)
        self.assertEqual(table["user_prompt_hash"][0].as_py(), result.user_prompt_hash)

    def test_relative_input_reference_survives_moving_phase_folder(self):
        save_task_manifest(self.build(), self.path)
        moved = self.directory.rename(self.directory.with_name("moved_phase"))
        self.path = moved / self.path.name
        self.assertEqual(self.load(), build_tasks(self.inputs, self.configs, "smoke_test"))

    def test_rejects_changed_inputs_even_with_the_same_keys(self):
        save_task_manifest(self.build(), self.path)
        self.inputs[0] = ExtractionInput("r2", "d1", "Changed OP", "  First reply\n")
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "Prepared input file hash"):
            self.load()

    def test_rejects_changed_config_prompt_schema_or_requested_phase(self):
        save_task_manifest(self.build(), self.path)
        configs = deepcopy(self.configs)
        configs["experiment"]["execution"]["max_retries"] += 1
        cases = [
            ("config_hash", {"configs": configs}),
            ("system_prompt_hash", {"system_prompt": self.prompt + " "}),
            ("schema_hash", {"schema": {**self.schema, "title": "Changed schema"}}),
            ("Manifest phase", {"expected_phase": "pilot"}),
        ]
        for error, overrides in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.load(**overrides)

    def test_rejects_incomplete_reordered_or_changed_rows(self):
        save_task_manifest(self.build(), self.path)
        table = pq.ParquetFile(self.path).read()
        changed_prompts = table.set_column(
            5, table.schema.field("user_prompt_hash"), pa.array(["changed"] * table.num_rows)
        )
        for changed in (table.slice(1), table.take([1, 0, 2, 3]), changed_prompts):
            with self.subTest(rows=changed.num_rows), self.assertRaisesRegex(ValueError, "Saved task rows"):
                pq.write_table(changed, self.path)
                self.load()

    def test_rejects_wrong_preparation_phase_when_metadata_is_available(self):
        metadata = {
            "phase": "smoke_test",
            "split": "train",
            "sampled_pairs": 10,
            "unique_extraction_inputs": len(self.inputs),
        }
        metadata_path = self.directory / "preparation_metadata.json"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(self.build().num_rows, 4)
        with self.assertRaisesRegex(ValueError, "Prepared dataset phase"):
            self.build(phase="pilot")

    def test_save_is_repeatable_and_preserves_an_existing_different_plan(self):
        manifest = self.build()
        save_task_manifest(manifest, self.path)
        original_bytes = self.path.read_bytes()
        save_task_manifest(manifest, self.path)
        with self.assertRaisesRegex(FileExistsError, "A different task manifest"):
            save_task_manifest(self.build(system_prompt="Different instructions."), self.path)
        self.assertEqual(self.path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
