import sys
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from extractor import (
    ExtractionInput,
    ExtractionResult,
    ExtractionStatus,
    compute_input_hash,
    build_extraction_id,
)


extraction_input = ExtractionInput(
    reply_id="reply_001",
    discussion_id="discussion_001",
    op_text="Education should not be free.",
    reply_text="Education is an investment.",
)

# hash test

hash_1 = compute_input_hash(extraction_input)

hash_2 = compute_input_hash(extraction_input)

assert hash_1 == hash_2

assert len(hash_1) == 64

print("Input hash reproducibility test passed.")

# extraction identity 

def make_id(
    model_name="qwen",
    run_number=1,
    prompt_hash="prompt_v2_hash",
):

    return build_extraction_id(
        extraction_input=extraction_input,
        phase="smoke_test",
        model_name=model_name,
        run_number=run_number,
        config_hash="example_config_hash",
        prompt_hash=prompt_hash,
    )


assert make_id() == make_id()

assert make_id() != make_id(
    model_name="gpt"
)

assert make_id() != make_id(
    run_number=2
)

assert make_id() != make_id(
    prompt_hash="different_prompt_hash"
)

print("Extraction identity test passed.")

# whitespace 

modified_input = ExtractionInput(
    reply_id="reply_001",
    discussion_id="discussion_001",
    op_text="Education should not be free.",
    reply_text="Education is an\ninvestment.",
)

assert modified_input.reply_text == (
    "Education is an\ninvestment."
)

assert compute_input_hash(
    modified_input
) != compute_input_hash(
    extraction_input
)

print("Whitespace preservation test passed.")

# fails 

result = ExtractionResult(
    extraction_id=make_id(),
    reply_id=extraction_input.reply_id,
    discussion_id=extraction_input.discussion_id,
    phase="smoke_test",
    model_name="qwen",
    run_number=1,
    input_hash=compute_input_hash(
        extraction_input
    ),
    config_hash="example_config_hash",
    prompt_hash="prompt_v2_hash",
    status=ExtractionStatus.API_FAILED,
    attempt_count=1,
    error={
        "type": "ConnectionError",
        "message": "Example API failure.",
    },
)

assert not result.is_successful

assert result.features is None

assert result.feature_vector is None

assert result.cost is None

print("Failed extraction representation test passed.")

# seralization

serialized = json.dumps(
    result.to_dict(),
    ensure_ascii=False,
)

deserialized = json.loads(serialized)

assert deserialized["status"] == "api_failed"

assert deserialized["feature_vector"] is None

assert deserialized["extraction_id"] == make_id()

print("Extraction serialization test passed.")

# reject empty 

try:

    ExtractionInput(
        reply_id="reply_001",
        discussion_id="discussion_001",
        op_text="Education should not be free.",
        reply_text="   ",
    )

except ValueError:

    pass

else:

    raise AssertionError(
        "Empty reply should raise ValueError."
    )

print("Empty input validation test passed.")


# metrics

from extractor import (
    ExtractionAttempt,
    is_retryable_api_error,
    compute_retry_delay,
)


result.attempts = [

    ExtractionAttempt(
        attempt_number=1,
        status=ExtractionStatus.VALIDATION_FAILED,
        response={
            "usage": {
                "cost": 0.0005,
            },
            "latency_seconds": 10.0,
        },
        retryable=True,
        elapsed_seconds=10.2,
    ),

    ExtractionAttempt(
        attempt_number=2,
        status=ExtractionStatus.API_FAILED,
        response=None,
        retryable=True,
        elapsed_seconds=3.0,
    ),

    ExtractionAttempt(
        attempt_number=3,
        status=ExtractionStatus.SUCCESS,
        response={
            "usage": {
                "cost": 0.0006,
            },
            "latency_seconds": 12.0,
        },
        elapsed_seconds=12.3,
    ),
]

result.attempt_count = 3

assert abs(
    result.total_cost - 0.0011
) < 1e-10

assert result.unknown_cost_attempt_count == 1

assert result.total_api_latency_seconds == 22.0

assert abs(
    result.total_attempt_elapsed_seconds - 25.5
) < 1e-10

print("Attempt aggregation test passed.")


# seralization 

serialized = json.dumps(
    result.to_dict(),
    allow_nan=False,
)

deserialized = json.loads(serialized)

assert len(deserialized["attempts"]) == 3

assert (
    deserialized["attempts"][0]["status"]
    == "validation_failed"
)

assert (
    deserialized["attempts"][1]["status"]
    == "api_failed"
)

assert (
    deserialized["attempts"][2]["status"]
    == "success"
)

print("Attempt serialization test passed.")

# retryable err classification 

assert is_retryable_api_error(
    ConnectionError("Connection failed")
)

assert is_retryable_api_error(
    TimeoutError("Request timed out")
)

assert not is_retryable_api_error(
    ValueError("Invalid configuration")
)

assert not is_retryable_api_error(
    KeyError("Missing configuration")
)

print("Retry classification test passed.")

# Exponential backoff

assert compute_retry_delay(
    retry_number=1,
    jitter=False,
) == 2.0

assert compute_retry_delay(
    retry_number=2,
    jitter=False,
) == 4.0

assert compute_retry_delay(
    retry_number=3,
    jitter=False,
) == 8.0

assert compute_retry_delay(
    retry_number=10,
    jitter=False,
) == 60.0

print("Exponential backoff test passed.")

# jitter 

for _ in range(100):

    delay = compute_retry_delay(
        retry_number=1,
        base_delay=2.0,
        jitter=True,
    )

    assert 1.6 <= delay <= 2.4

print("Retry jitter test passed.")

