import sys
import json

from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from config_loader import load_configs
from config_validator import validate_configs

from extractor import (
    ArgumentativeExtractor,
    ExtractionInput,
    ExtractionStatus,
)

configs = load_configs(ROOT / "config")
for setting in ("validation_version", "max_validation_repairs"):
    configs["experiment"]["execution"].pop(setting, None)

configs["experiment"]["execution"][
    "max_retries"
] = 0

validate_configs(configs)

with (ROOT / "schemas" / "extraction.json").open() as f:
    schema = json.load(f)

fixture_dir = (
    ROOT
    / "experiments"
    / "connection_test"
)

class MockExtractionClient:

    def __init__(self, response: dict):

        self.response = response

        self.call_count = 0

        self.requests = []

    def extract(self, **kwargs):

        self.call_count += 1

        self.requests.append(kwargs)

        return deepcopy(self.response)
    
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


def make_extractor(filename):

    with (fixture_dir / filename).open() as f:
        response = json.load(f)

    mock_client = MockExtractionClient(
        response
    )

    extractor = ArgumentativeExtractor(
        configs=configs,
        schema=schema,
        system_prompt="Offline integration test.",
        client=mock_client,
    )

    return extractor, mock_client

###################################
# TEST SUCCESFUL MODELS
###################################

successful_fixtures = {
    "qwen_v2.json": "qwen",
    "gpt_V3-improve-reasoning.json": "gpt",
}

for filename, model_name in (
    successful_fixtures.items()
):

    extractor, mock_client = make_extractor(
        filename
    )

    result = extractor.extract(
        extraction_input=extraction_input,
        model_name=model_name,
        phase="integration_test",
        run_number=1,
    )

    assert result.is_successful, result.error

    assert result.status == (
        ExtractionStatus.SUCCESS
    )

    assert result.attempt_count == 1

    assert mock_client.call_count == 1

    assert result.response is not None

    assert result.extraction is not None

    assert result.validation_report["is_valid"]

    assert len(result.features) == 25

    assert len(result.feature_vector) == 25

    assert result.error is None

    assert result.cost is not None

    # Confirm the complete result can be serialized
    json.dumps(result.to_dict(), allow_nan=False)

    print(
        f"Successful extraction test passed: "
        f"{filename}"
    )

##############
# TEST INVAILD 
##############

invalid_fixtures = {
    "qwen_V3.json": "qwen",
    "gpt_V3.json": "gpt",
}

for filename, model_name in (
    invalid_fixtures.items()
):

    extractor, mock_client = make_extractor(
        filename
    )

    result = extractor.extract(
        extraction_input=extraction_input,
        model_name=model_name,
        phase="integration_test",
        run_number=1,
    )

    assert not result.is_successful

    assert result.status == (
        ExtractionStatus.VALIDATION_FAILED
    )

    assert result.attempt_count == 1

    assert result.response is not None

    assert result.validation_report is not None

    assert not result.validation_report["is_valid"]

    assert result.features is None

    assert result.feature_vector is None

    assert result.cost is not None

    print(
        f"Invalid extraction test passed: "
        f"{filename}"
    )
    
###########
# API FAILURES
###########

class FailingExtractionClient:

    def extract(self, **kwargs):

        raise ConnectionError(
            "Simulated API connection failure."
        )


extractor = ArgumentativeExtractor(
    configs=configs,
    schema=schema,
    system_prompt="Offline integration test.",
    client=FailingExtractionClient(),
)

result = extractor.extract(
    extraction_input=extraction_input,
    model_name="qwen",
    phase="integration_test",
    run_number=1,
)

assert result.status == ExtractionStatus.API_FAILED

assert result.attempt_count == 1

assert result.response is None

assert result.features is None

assert result.feature_vector is None

assert result.error["type"] == "ConnectionError"

assert result.error["stage"] == "api_request"

print("API failure handling test passed.")

#########
# INPUT PROVISION AND LEAKAGE PREVENTION
#########

extractor, mock_client = make_extractor(
    "qwen_v2.json"
)

result = extractor.extract(
    extraction_input=extraction_input,
    model_name="qwen",
    phase="integration_test",
    run_number=1,
)

request = mock_client.requests[0]

user_payload = json.loads(
    request["user_prompt"]
)

assert set(user_payload) == {
    "op",
    "reply",
}

assert user_payload["op"] == (
    extraction_input.op_text
)

assert user_payload["reply"] == (
    extraction_input.reply_text
)

assert result.validation_report[
    "statistics"
]["recovered_span_count"] == 12

print("Input preservation test passed.")

print("Input leakage prevention test passed.")

print("Whitespace recovery integration test passed.")
