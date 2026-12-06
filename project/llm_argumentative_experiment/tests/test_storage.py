import sys
import json
import math
import sqlite3

from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from storage import ExtractionStore

from extractor import (
    ExtractionResult,
    ExtractionAttempt,
    ExtractionStatus,
)

result = ExtractionResult(
    extraction_id="test_extraction_001",
    reply_id="reply_001",
    discussion_id="discussion_001",
    phase="integration_test",
    model_name="qwen",
    run_number=1,
    input_hash="input_hash",
    config_hash="config_hash",
    prompt_hash="prompt_hash",
    status=ExtractionStatus.SUCCESS,
    attempt_count=2,

    response={
        "usage": {
            "cost": 0.0006,
        },
        "latency_seconds": 10.0,
    },

    features={
        "claim_count": {
            "value": 2,
            "status": "valid",
        },
    },

    feature_vector={
        "claim_count": 2,
    },

    attempts=[
        ExtractionAttempt(
            attempt_number=1,
            status=ExtractionStatus.VALIDATION_FAILED,
            response={
                "usage": {
                    "cost": 0.0005,
                },
                "latency_seconds": 9.0,
            },
            retryable=True,
        ),

        ExtractionAttempt(
            attempt_number=2,
            status=ExtractionStatus.SUCCESS,
            response={
                "usage": {
                    "cost": 0.0006,
                },
                "latency_seconds": 10.0,
            },
        ),
    ],
)

with TemporaryDirectory() as temp_dir:

    database_path = (
        Path(temp_dir) / "test_extractions.db"
    )

    store = ExtractionStore(database_path)

    assert database_path.exists()

    print("Database initialization test passed.")

    # Save the synthetic extraction

    store.save_result(result)

    assert store.exists(
        result.extraction_id
    )

    print("Extraction persistence test passed.")

    # Retrieve the complete result

    recovered = store.get_result(
        result.extraction_id
    )

    assert recovered == result.to_dict()

    print("Extraction round-trip test passed.")

    # Retrieve individual attempts

    attempts = store.get_attempts(
        result.extraction_id
    )

    assert len(attempts) == 2

    assert attempts == [
        attempt.to_dict()
        for attempt in result.attempts
    ]

    print("Attempt persistence test passed.")

    # Retrieve extraction status

    assert store.get_status(
        result.extraction_id
    ) == "success"

    print("Status retrieval test passed.")

    # Test nonexistent extraction

    assert not store.exists("missing_id")

    assert store.get_result("missing_id") is None

    assert store.get_status("missing_id") is None

    assert store.get_attempts("missing_id") == []

    print("Missing extraction test passed.")

    # Test duplicate protection

    try:

        store.save_result(result)

    except sqlite3.IntegrityError:

        pass

    else:

        raise AssertionError(
            "Duplicate extraction should be rejected."
        )

    assert len(
        store.get_attempts(result.extraction_id)
    ) == 2

    print("Duplicate protection test passed.")

    # Summary statistics

    summary = store.get_summary()

    assert len(summary) == 1

    assert summary[0]["extraction_count"] == 1

    assert summary[0]["attempt_count"] == 2

    assert math.isclose(
        summary[0]["total_cost"],
        0.0011,
    )

    print("Summary statistics test passed.")

    # Reopen the database

    reopened_store = ExtractionStore(
        database_path
    )

    assert reopened_store.get_result(
        result.extraction_id
    ) == result.to_dict()

    print("Database reopening test passed.")
    
