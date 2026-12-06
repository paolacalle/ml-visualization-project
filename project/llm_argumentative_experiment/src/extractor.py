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