import sys
import json

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from config_loader import load_configs

from extractor import (
    ArgumentativeExtractor,
    ExtractionInput,
)

from storage import ExtractionStore

from runner import ExperimentRunner


configs = load_configs(ROOT / "config")
for setting in ("validation_version", "max_validation_repairs"):
    configs["experiment"]["execution"].pop(setting, None)

with (ROOT / "schemas" / "extraction.json").open() as f:

    schema = json.load(f)


fixture_dir = (
    ROOT
    / "experiments"
    / "connection_test"
)


with (fixture_dir / "qwen_v2.json").open() as f:

    valid_response = json.load(f)


with (fixture_dir / "qwen_V3.json").open() as f:

    invalid_response = json.load(f)
    
extraction_input = ExtractionInput(
    reply_id="synthetic_reply_001",
    discussion_id="synthetic_discussion_001",

    op_text="""
College education should not be free because it
would increase government spending and place an
unfair burden on taxpayers.
""".strip(),

    reply_text="""
I understand your concern about the financial
burden on taxpayers.

However, reducing student debt could increase
consumer spending and economic growth.

My sister was unable to attend college because
she could not afford tuition.

Rather than viewing education solely as a
government expense, consider it a long-term
investment in human capital.
""".strip(),
)

class MockExtractionClient:

    def __init__(self, response):

        self.response = response

        self.call_count = 0

    def extract(self, **kwargs):

        self.call_count += 1

        return deepcopy(self.response)
    
def make_runner(
    database_path,
    response,
    resume=True,
    system_prompt="Offline runner test.",
    custom_schema=None,
):

    client = MockExtractionClient(response)

    extractor = ArgumentativeExtractor(
        configs=configs,
        schema=(
            schema
            if custom_schema is None
            else custom_schema
        ),
        system_prompt=system_prompt,
        client=client,
        sleep_fn=lambda _: None,
    )

    store = ExtractionStore(database_path)

    runner = ExperimentRunner(
        extractor=extractor,
        store=store,
        resume=resume,
    )

    return runner, client

with TemporaryDirectory() as temp_dir:

    database_path = (
        Path(temp_dir) / "runner_test.db"
    )

    task = {
        "extraction_input": extraction_input,
        "model_name": "qwen",
        "phase": "integration_test",
        "run_number": 1,
    }

    runner, client = make_runner(
        database_path,
        valid_response,
    )

    # Test 1: New extraction

    first = runner.run_one(**task)

    assert first.is_successful

    assert not first.skipped

    assert client.call_count == 1

    assert runner.store.exists(
        first.extraction_id
    )

    print("New extraction execution test passed.")


    # Test 2: Skip existing extraction

    second = runner.run_one(**task)

    assert second.skipped

    assert second.is_successful

    assert client.call_count == 1

    assert first.extraction_id == second.extraction_id

    assert first.result == second.result

    print("Checkpoint skip test passed.")


    # Test 3: Simulate process restart

    restarted_runner, restarted_client = make_runner(
        database_path,
        valid_response,
    )

    resumed = restarted_runner.run_one(**task)

    assert resumed.skipped

    assert resumed.is_successful

    assert restarted_client.call_count == 0

    assert resumed.result == first.result

    print("Process restart recovery test passed.")


    # Test 4: Different experimental run

    new_run = restarted_runner.run_one(
        **{
            **task,
            "run_number": 2,
        }
    )

    assert not new_run.skipped

    assert new_run.is_successful

    assert new_run.extraction_id != first.extraction_id

    assert restarted_client.call_count == 1

    print("Independent run identity test passed.")


    # Test 5: Changed system prompt

    changed_runner, changed_client = make_runner(
        database_path,
        valid_response,
        system_prompt="Changed offline prompt.",
    )

    changed = changed_runner.run_one(**task)

    assert not changed.skipped

    assert changed.extraction_id != first.extraction_id

    assert changed_client.call_count == 1

    print("Changed prompt identity test passed.")


    # Test 6: Failed extraction checkpoint

    failing_runner, failing_client = make_runner(
        database_path,
        invalid_response,
    )

    failed_task = {
        **task,
        "run_number": 3,
    }

    failed = failing_runner.run_one(
        **failed_task
    )

    assert not failed.is_successful

    assert not failed.skipped

    expected_attempts = (
        configs["experiment"]["execution"]
        ["max_retries"] + 1
    )

    assert failing_client.call_count == (
        expected_attempts
    )

    assert failed.result["feature_vector"] is None

    print("Failed extraction persistence test passed.")


    # Test 7: Do not retry completed failures on resume

    resumed_failure = failing_runner.run_one(
        **failed_task
    )

    assert resumed_failure.skipped

    assert not resumed_failure.is_successful

    assert failing_client.call_count == (
        expected_attempts
    )

    assert resumed_failure.result == failed.result

    print("Failed extraction resume test passed.")


    # Test 8: Resume disabled

    strict_runner, strict_client = make_runner(
        database_path,
        valid_response,
        resume=False,
    )

    try:

        strict_runner.run_one(**task)

    except FileExistsError:

        pass

    else:

        raise AssertionError(
            "Existing extraction should not be overwritten."
        )

    assert strict_client.call_count == 0

    print("Disabled resume protection test passed.")


    # Test 9: Changed schema

    modified_schema = deepcopy(schema)

    modified_schema["description"] = (
        "Modified schema identity test."
    )

    schema_runner, schema_client = make_runner(
        database_path,
        valid_response,
        custom_schema=modified_schema,
    )

    schema_result = schema_runner.run_one(**task)

    assert not schema_result.skipped

    assert schema_result.extraction_id != (
        first.extraction_id
    )

    assert schema_client.call_count == 1

    print("Changed schema identity test passed.")


    # Test 10: Checkpoint count

    summary = runner.store.get_summary()

    assert sum(
        row["extraction_count"]
        for row in summary
    ) == 5

    print("Checkpoint record count test passed.")
    

from extractor import build_extraction_id


identity_kwargs = {
    "extraction_input": extraction_input,
    "phase": "integration_test",
    "model_name": "qwen",
    "run_number": 1,
    "config_hash": "example_config",
    "prompt_hash": "example_prompt",
    "schema_hash": "example_schema",
}

id_a = build_extraction_id(
    **identity_kwargs,
    user_prompt_hash="user_prompt_a",
)

id_b = build_extraction_id(
    **identity_kwargs,
    user_prompt_hash="user_prompt_b",
)

assert id_a != id_b

print("User prompt identity test passed.")
