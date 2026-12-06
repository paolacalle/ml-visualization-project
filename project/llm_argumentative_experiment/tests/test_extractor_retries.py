import sys
import json
import math

from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from config_loader import load_configs

from extractor import (
    ArgumentativeExtractor,
    ExtractionInput,
    ExtractionStatus,
)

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


def load_response(filename):

    with (fixture_dir / filename).open() as f:

        return json.load(f)


valid_response = load_response(
    "qwen_v2.json"
)

invalid_response = load_response(
    "qwen_V3.json"
)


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

# mock clint 

class SequenceExtractionClient:

    def __init__(self, outcomes):

        self.outcomes = list(outcomes)

        self.call_count = 0

        self.requests = []

    def extract(self, **kwargs):

        self.call_count += 1

        self.requests.append(kwargs)

        if not self.outcomes:

            raise AssertionError(
                "Unexpected additional API attempt."
            )

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, Exception):

            raise outcome

        return deepcopy(outcome)
    
# helpers

def run_extraction(outcomes):

    mock_client = SequenceExtractionClient(
        outcomes
    )

    recorded_delays = []

    extractor = ArgumentativeExtractor(
        configs=configs,
        schema=schema,
        system_prompt="Offline retry test.",
        client=mock_client,
        sleep_fn=recorded_delays.append,
    )

    result = extractor.extract(
        extraction_input=extraction_input,
        model_name="qwen",
        phase="integration_test",
        run_number=1,
    )

    return (
        result,
        mock_client,
        recorded_delays,
    )
    
# success 

result, client, delays = run_extraction([
    valid_response,
])

assert result.is_successful

assert client.call_count == 1

assert result.attempt_count == 1

assert len(result.attempts) == 1

assert delays == []

print("Immediate success test passed.")

# recover from invalid extraction

result, client, delays = run_extraction([
    invalid_response,
    valid_response,
])

assert result.is_successful

assert client.call_count == 2

assert result.attempt_count == 2

assert len(result.attempts) == 2

assert result.attempts[0].status == (
    ExtractionStatus.VALIDATION_FAILED
)

assert result.attempts[1].status == (
    ExtractionStatus.SUCCESS
)

assert len(result.feature_vector) == 25

assert len(delays) == 1

assert math.isclose(
    result.total_cost,
    invalid_response["usage"]["cost"]
    + valid_response["usage"]["cost"],
)

print("Validation failure recovery test passed.")

# recover from temp API failure

result, client, delays = run_extraction([
    TimeoutError("Simulated timeout"),
    valid_response,
])

assert result.is_successful

assert result.attempt_count == 2

assert client.call_count == 2

assert result.attempts[0].status == (
    ExtractionStatus.API_FAILED
)

assert result.unknown_cost_attempt_count == 1

assert len(delays) == 1

print("Temporary API failure recovery test passed.")

# use all retries

max_attempts = (
    configs["experiment"]["execution"]
    ["max_retries"] + 1
)

result, client, delays = run_extraction([
    invalid_response
] * max_attempts)

assert not result.is_successful

assert result.status == (
    ExtractionStatus.VALIDATION_FAILED
)

assert result.attempt_count == max_attempts

assert client.call_count == max_attempts

assert len(delays) == max_attempts - 1

assert result.features is None

assert result.feature_vector is None

assert math.isclose(
    result.total_cost,
    invalid_response["usage"]["cost"]
    * max_attempts,
)

print("Retry exhaustion test passed.")

# non-retryable failure 

result, client, delays = run_extraction([
    ValueError("Invalid request configuration"),
])

assert not result.is_successful

assert client.call_count == 1

assert result.attempt_count == 1

assert not result.retryable

assert delays == []

print("Non-retryable failure test passed.")

# multiple failure pints 

result, client, delays = run_extraction([
    invalid_response,
    ConnectionError("Connection interrupted"),
    valid_response,
])

assert result.is_successful

assert result.attempt_count == 3

assert len(delays) == 2

assert [
    attempt.status
    for attempt in result.attempts
] == [
    ExtractionStatus.VALIDATION_FAILED,
    ExtractionStatus.API_FAILED,
    ExtractionStatus.SUCCESS,
]

assert result.unknown_cost_attempt_count == 1

print("Mixed failure recovery test passed.")

assert all(
    request == client.requests[0]
    for request in client.requests
)

print("Retry request consistency test passed.")


# seralization res

serialized = json.dumps(
    result.to_dict(),
    allow_nan=False,
)

deserialized = json.loads(serialized)

assert deserialized["attempt_count"] == 3

assert len(deserialized["attempts"]) == 3

assert deserialized["status"] == "success"

assert len(deserialized["feature_vector"]) == 25

print("Complete retry serialization test passed.")


assert client.call_count == 3

assert len(result.attempts) == 3

assert [
    attempt.attempt_number
    for attempt in result.attempts
] == [1, 2, 3]

assert result.attempts[-1].retry_delay_seconds is None

assert result.error is None

assert len(result.feature_vector) == 25
