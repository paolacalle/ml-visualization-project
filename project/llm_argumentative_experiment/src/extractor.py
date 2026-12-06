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