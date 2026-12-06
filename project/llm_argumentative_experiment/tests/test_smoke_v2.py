import json
import sys
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from client import AuthenticationFailure, build_generation_schema
from config_loader import load_configs
from extractor import ArgumentativeExtractor, ExtractionInput
from schema_builder import build_schema
from test_batch_runner import mock_extraction
from validator import ExtractionValidator, match_span


class SmokeV2Tests(unittest.TestCase):
    def setUp(self):
        configs = load_configs(ROOT / "config")
        configs["experiment"]["execution"].update(validation_version=2, max_validation_repairs=2)
        self.configs = configs
        self.schema = build_schema(configs, couple_status_and_value=True)
        self.client = Mock()
        self.input = ExtractionInput("r1", "d1", "A title\n\nAn OP.", "I suggest small steps.")
        self.extractor = ArgumentativeExtractor(
            configs, self.schema, "Offline system prompt", client=self.client, sleep_fn=lambda _: None
        )

    def run_one(self):
        return self.extractor.extract(self.input, "gpt", "smoke_test", 1)

    def test_provider_moderation_is_saved_as_a_terminal_error(self):
        self.client.extract.return_value = {
            "finish_reason": "error",
            "raw_response": {"choices": [{"error": {
                "code": 403, "message": "Output data may contain inappropriate content.",
            }}]},
            "usage": {"cost": 0.0},
        }
        result = self.run_one()
        self.client.extract.assert_called_once()
        self.assertEqual(result.status.value, "api_failed")
        self.assertEqual(result.error["category"], "moderation")
        self.assertIsNone(result.validation_report)
        self.assertEqual(result.total_cost, 0)

    def test_authentication_stops_execution(self):
        self.client.extract.return_value = {"raw_response": {"error": {"code": 401}}}
        with self.assertRaises(AuthenticationFailure):
            self.run_one()
        self.client.extract.assert_called_once()

    def test_repairs_and_transient_retries_use_different_attempt_labels(self):
        valid = partial(mock_extraction, schema=self.schema)

        def respond(**request):
            if self.client.extract.call_count == 1:
                return {"finish_reason": "stop", "content": "{"}
            if self.client.extract.call_count == 2:
                raise TimeoutError("Offline timeout")
            return valid(**request)

        self.client.extract.side_effect = respond
        result = self.run_one()
        self.assertTrue(result.is_successful)
        base = self.extractor.initialize_result(self.input, "gpt", "smoke_test", 1)
        self.assertEqual(result.extraction_id, base.extraction_id)
        self.assertEqual([a.request_kind for a in result.attempts], [
            "generation", "validation_repair", "transient_retry",
        ])
        self.assertEqual(result.attempts[1].request_prompt_hash, result.attempts[2].request_prompt_hash)
        repair = json.loads(self.client.extract.call_args_list[1].kwargs["user_prompt"])
        self.assertEqual(repair["reply"], self.input.reply_text)
        self.assertEqual(repair["validation_repair"]["issues"][0]["code"], "INVALID_JSON")

    def test_bold_recovery_preserves_offsets_and_requires_a_unique_match(self):
        source = "We should try **small steps** today."
        match = match_span("try small steps today.", source, allow_markdown_bold=True)
        self.assertEqual(source[match.start:match.end], "try **small steps** today.")
        self.assertEqual(match.normalization, ("markdown_bold",))
        self.assertEqual(
            match_span("try small steps today.", source + " " + source, allow_markdown_bold=True).status,
            "unmatched",
        )
        self.assertEqual(match_span("try bold steps today.", source, allow_markdown_bold=True).status, "unmatched")

    def test_status_coupling_and_role_deduplication(self):
        response = mock_extraction(
            schema=self.schema, user_prompt=self.extractor.prepare_user_prompt(self.input),
            model_name="gpt", system_prompt="",
        )
        parsed = json.loads(response["content"])
        parsed["nodes"][0]["roles"] = ["claim", "claim"]
        response["content"] = json.dumps(parsed)
        validator = ExtractionValidator(self.configs, self.schema)
        extraction, report = validator.validate(response, self.input.op_text, self.input.reply_text)
        self.assertEqual(extraction["nodes"][0]["roles"], ["claim"])
        self.assertIn("DUPLICATE_ROLES_REMOVED", {warning.code for warning in report.warnings})
        name = next(iter(parsed["features"]))
        parsed["features"][name].update(status="uncertain", value=1)
        response["content"] = json.dumps(parsed)
        invalid, report = validator.validate(response, self.input.op_text, self.input.reply_text)
        self.assertIsNone(invalid)
        self.assertTrue(any(error.code == "SCHEMA_VIOLATION" for error in report.errors))
        generation = build_generation_schema(self.schema)
        self.assertIn("anyOf", generation["properties"]["features"]["properties"][name])


if __name__ == "__main__":
    unittest.main()
