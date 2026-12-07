"""Replay saved responses against the revised validator without API requests."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from client import classify_provider_failure
from config_loader import load_configs
from dataset_loader import build_extraction_inputs, load_dataset
from extractor import compute_input_hash
from validator import ExtractionValidator


def replay(database, inputs_path, configs, schema, phase):
    inputs = {
        (item.discussion_id, item.reply_id): item
        for item in build_extraction_inputs(load_dataset(inputs_path))
    }
    configs["experiment"]["execution"]["validation_version"] = 2
    validator = ExtractionValidator(configs, schema)
    totals = defaultdict(Counter)
    skipped_provider_responses = defaultdict(Counter)
    corrections = defaultdict(Counter)
    remaining_errors = defaultdict(Counter)

    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        results = connection.execute(
            "SELECT result_json FROM extractions WHERE phase = ? ORDER BY extraction_id", (phase,)
        )
        for (raw,) in results:
            result = json.loads(raw)
            item = inputs[result["discussion_id"], result["reply_id"]]
            if compute_input_hash(item) != result["input_hash"]:
                raise ValueError(f"Archived input text does not match {result['extraction_id']}.")

            model = result["model_name"]
            counts = totals[model]
            counts["tasks"] += 1
            counts["saved_first_success"] += result["attempts"][0]["status"] == "success"
            saved_success = result["status"] == "success"
            counts["saved_eventual_success"] += saved_success
            first_accepted = None
            for attempt in result["attempts"]:
                counts["archived_attempts"] += 1
                response = attempt.get("response")
                if response is None:
                    skipped_provider_responses[model]["no_response"] += 1
                    continue
                failure = classify_provider_failure(response)
                if failure is not None:
                    skipped_provider_responses[model][failure.category] += 1
                    continue
                counts["replayed_responses"] += 1
                accepted, report = validator.validate(response, item.op_text, item.reply_text)
                corrections[model].update(
                    warning.code for warning in report.warnings
                    if warning.code in {"MARKDOWN_RECOVERED", "DUPLICATE_ROLES_REMOVED"}
                )
                if accepted is not None and first_accepted is None:
                    first_accepted = attempt["attempt_number"]
                if accepted is None:
                    remaining_errors[model].update({error.code for error in report.errors})

            replayed_success = first_accepted is not None
            counts["replayed_first_success"] += first_accepted == 1
            counts["replayed_eventual_success"] += replayed_success
            counts["recovered_tasks"] += replayed_success and not saved_success
            counts["regressed_tasks"] += saved_success and not replayed_success

    return {
        model: {
            **counts,
            "provider_exclusions": skipped_provider_responses[model],
            "normalization_warnings": corrections[model],
            "remaining_error_attempts": remaining_errors[model],
        }
        for model, counts in sorted(totals.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "inputs", "config-dir", "schema"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--phase", default="smoke_test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(
        args.database, args.inputs, load_configs(args.config_dir),
        json.loads(args.schema.read_text(encoding="utf-8")), args.phase,
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
