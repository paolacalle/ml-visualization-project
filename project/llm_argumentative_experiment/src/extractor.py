import json
import hashlib

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any

class ExtractionStatus(str, Enum):

    SUCCESS = "success"

    VALIDATION_FAILED = "validation_failed"

    API_FAILED = "api_failed"

    PROCESSING_FAILED = "processing_failed"
    

# frozen prevents the orignal text from 
# being modified by accdient 
@dataclass(frozen=True)
class ExtractionInput:

    reply_id: str

    discussion_id: str

    op_text: str

    reply_text: str

    def __post_init__(self):

        for name in (
            "reply_id",
            "discussion_id",
            "op_text",
            "reply_text",
        ):

            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():

                raise ValueError(
                    f"{name} must be a non-empty string."
                )
                
@dataclass
class ExtractionResult:

    # Identification
    extraction_id: str
    reply_id: str
    discussion_id: str

    # Experimental metadata
    phase: str
    model_name: str
    run_number: int

    # Reproducibility
    input_hash: str
    config_hash: str
    prompt_hash: str

    # Execution
    status: ExtractionStatus

    timestamp: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    attempt_count: int = 0

    # API response
    response: dict[str, Any] | None = None

    # Validated output
    extraction: dict[str, Any] | None = None

    validation_report: dict[str, Any] | None = None

    # Feature representations
    features: dict[str, dict] | None = None

    feature_vector: dict[str, int | None] | None = None

    # Error information
    error: dict[str, Any] | None = None
    
    @property
    def is_successful(self) -> bool:

        return self.status == ExtractionStatus.SUCCESS
    
    # API metadata properties 
    @property
    def cost(self) -> float | None:

        if self.response is None:
            return None

        usage = self.response.get("usage") or {}

        return usage.get("cost")


    @property
    def latency_seconds(self) -> float | None:

        if self.response is None:
            return None

        return self.response.get(
            "latency_seconds"
        )
    
    def to_dict(self) -> dict:
        """seralization method"""
        result = asdict(self)

        result["status"] = self.status.value

        return result
            
#### EXTRCATION IDENTITY ####
    
def hash_payload(payload: dict) -> str:

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()
    
def compute_input_hash(
    extraction_input: ExtractionInput,
) -> str:

    return hash_payload({
        "op_text": extraction_input.op_text,
        "reply_text": extraction_input.reply_text,
    })
    
def build_extraction_id(
    extraction_input: ExtractionInput,
    phase: str,
    model_name: str,
    run_number: int,
    config_hash: str,
    prompt_hash: str,
) -> str:

    if run_number < 1:

        raise ValueError(
            "run_number must be positive."
        )

    return hash_payload({
        "reply_id": extraction_input.reply_id,
        "discussion_id": extraction_input.discussion_id,
        "input_hash": compute_input_hash(
            extraction_input
        ),
        "phase": phase,
        "model_name": model_name,
        "run_number": run_number,
        "config_hash": config_hash,
        "prompt_hash": prompt_hash,
    })