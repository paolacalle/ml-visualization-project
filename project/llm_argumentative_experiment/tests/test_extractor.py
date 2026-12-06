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