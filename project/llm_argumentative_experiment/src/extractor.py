import json
import hashlib

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import time
import random

from openai import (
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
)

from copy import deepcopy

# internal pkg imports
from client import AuthenticationFailure, ExtractionClient, classify_provider_failure
from validator import ExtractionValidator

from prompt_builder import build_user_prompt, build_validation_repair_prompt

from feature_builder import (
    build_features,
    build_feature_vector,
)

from config_loader import config_hash

def is_retryable_api_error(error: Exception) -> bool:

    if isinstance(
        error,
        (
            APIConnectionError,
            APITimeoutError,
            ConnectionError,
            TimeoutError,
        ),
    ):

        return True

    if isinstance(error, APIStatusError):

        status_code = error.status_code

        return (
            status_code in {408, 429}
            or 500 <= status_code <= 599
        )

    return False

def compute_retry_delay(
    retry_number: int,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    jitter: bool = True,
) -> float:

    if retry_number < 1:
        raise ValueError(
            "retry_number must be positive."
        )

    if base_delay < 0 or max_delay < 0:
        raise ValueError(
            "Delay values must be nonnegative."
        )

    delay = min(
        base_delay * (2 ** (retry_number - 1)),
        max_delay,
    )

    # jitter allows 
    if jitter:
        delay = min(
            delay * random.uniform(0.8, 1.2),
            max_delay,
        )

    return delay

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
class ExtractionAttempt:

    attempt_number: int

    status: ExtractionStatus

    timestamp: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    response: dict[str, Any] | None = None

    validation_report: dict[str, Any] | None = None

    error: dict[str, Any] | None = None

    retryable: bool = False

    elapsed_seconds: float | None = None

    retry_delay_seconds: float | None = None
    request_kind: str = "generation"
    request_prompt_hash: str | None = None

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

        result = asdict(self)

        result["status"] = self.status.value

        return result

            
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
    
    # extraction attempts
    attempts: list[ExtractionAttempt] = field(
        default_factory=list
    )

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
    
    retryable: bool = False
    
    user_prompt_hash: str | None = None

    schema_hash: str | None = None
    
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
        
    @property
    def total_cost(self) -> float | None:

        costs = [
            attempt.cost
            for attempt in self.attempts
            if attempt.cost is not None
        ]

        if not costs:
            return None

        return sum(costs)
    
    @property
    def unknown_cost_attempt_count(self) -> int:

        return sum(
            attempt.cost is None
            for attempt in self.attempts
        )
        
    @property
    def total_api_latency_seconds(self) -> float | None:

        latencies = [
            attempt.latency_seconds
            for attempt in self.attempts
            if attempt.latency_seconds is not None
        ]

        if not latencies:
            return None

        return sum(latencies)
    
    @property
    def total_attempt_elapsed_seconds(self) -> float | None:

        durations = [
            attempt.elapsed_seconds
            for attempt in self.attempts
            if attempt.elapsed_seconds is not None
        ]

        if not durations:
            return None

        return sum(durations)
        
    def to_dict(self) -> dict:

        result = asdict(self)

        result["status"] = self.status.value

        result["attempts"] = [
            attempt.to_dict()
            for attempt in self.attempts
        ]

        result["total_cost"] = self.total_cost

        result["unknown_cost_attempt_count"] = (
            self.unknown_cost_attempt_count
        )

        result["total_api_latency_seconds"] = (
            self.total_api_latency_seconds
        )

        result["total_attempt_elapsed_seconds"] = (
            self.total_attempt_elapsed_seconds
        )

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
    user_prompt_hash: str | None = None,
    schema_hash: str | None = None,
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
        "user_prompt_hash": user_prompt_hash,
        "schema_hash": schema_hash,
    })
    
class ArgumentativeExtractor:

    def __init__(
        self,
        configs: dict,
        schema: dict,
        system_prompt: str,
        client: ExtractionClient | None = None,
        sleep_fn=None,
    ):

        self.configs = deepcopy(configs)

        self.schema = deepcopy(schema)

        self.system_prompt = system_prompt

        # Dependency injection
        self.client = (
            client
            if client is not None
            else ExtractionClient(self.configs, schema=self.schema)
        )

        self.validator = ExtractionValidator(
            configs=self.configs,
            schema=self.schema,
        )

        self.config_hash = config_hash(
            self.configs
        )

        self.prompt_hash = hashlib.sha256(
            system_prompt.encode("utf-8")
        ).hexdigest()

        execution_config = (
            self.configs["experiment"]["execution"]
        )

        self.max_retries = execution_config[
            "max_retries"
        ]

        self.retry_delay_seconds = execution_config[
            "retry_delay_seconds"
        ]

        self.max_validation_repairs = execution_config.get("max_validation_repairs")
        if self.max_validation_repairs is not None and (
            type(self.max_validation_repairs) is not int
            or not 0 <= self.max_validation_repairs <= self.max_retries
        ):
            raise ValueError("max_validation_repairs must be between zero and max_retries.")

        self.sleep_fn = (
            sleep_fn
            if sleep_fn is not None
            else time.sleep
        )

        self.schema_hash = hash_payload(
            self.schema
        )

        
    def prepare_user_prompt(
        self,
        extraction_input: ExtractionInput,
    ) -> str:

        return build_user_prompt(
            op_text=extraction_input.op_text,
            reply_text=extraction_input.reply_text,
        )
            
    def initialize_result(
        self,
        extraction_input: ExtractionInput,
        model_name: str,
        phase: str,
        run_number: int,
        user_prompt: str | None = None,
    ) -> ExtractionResult:
        
        if user_prompt is None:

            user_prompt = self.prepare_user_prompt(
                extraction_input
            )

        user_prompt_hash = hashlib.sha256(
            user_prompt.encode("utf-8")
        ).hexdigest()

        extraction_id = build_extraction_id(
            extraction_input=extraction_input,
            phase=phase,
            model_name=model_name,
            run_number=run_number,
            config_hash=self.config_hash,
            prompt_hash=self.prompt_hash,
            user_prompt_hash=user_prompt_hash,
            schema_hash=self.schema_hash,
        )

        return ExtractionResult(
            extraction_id=extraction_id,
            reply_id=extraction_input.reply_id,
            discussion_id=extraction_input.discussion_id,
            phase=phase,
            model_name=model_name,
            run_number=run_number,
            input_hash=compute_input_hash(
                extraction_input
            ),
            config_hash=self.config_hash,
            prompt_hash=self.prompt_hash,
            status=ExtractionStatus.PROCESSING_FAILED,
            attempt_count=0,
            user_prompt_hash=user_prompt_hash,
            schema_hash=self.schema_hash,
        )
        
    def _extract_once(
    self,
    extraction_input: ExtractionInput,
    model_name: str,
    phase: str,
    run_number: int,
    user_prompt: str,
        *,
        request_prompt: str | None = None,
    ) -> ExtractionResult:

        result = self.initialize_result(
            extraction_input=extraction_input,
            model_name=model_name,
            phase=phase,
            run_number=run_number,
            user_prompt=user_prompt,
        )

        # Stage 2: Request LLM extraction

        try:

            result.attempt_count += 1

            result.response = self.client.extract(
                model_name=model_name,
                system_prompt=self.system_prompt,
                user_prompt=user_prompt if request_prompt is None else request_prompt,
            )

        except Exception as error:

            code = getattr(error, "status_code", None)
            body = getattr(error, "body", None)
            failure = classify_provider_failure(body if isinstance(body, dict) else {}, code)
            if failure is not None and failure.category == "authentication":
                raise AuthenticationFailure("The provider rejected the API credentials.") from None
            result.status = ExtractionStatus.API_FAILED

            result.retryable = failure.retryable if failure is not None else is_retryable_api_error(error)

            result.error = {
                "stage": "api_request",
                "type": type(error).__name__,
                "message": str(error),
                "status_code": code,
            }
            if failure is not None:
                result.error["category"] = failure.category

            return result

        failure = classify_provider_failure(result.response)
        if failure is not None and (failure.category != "truncated" or self.validator.remediate):
            if failure.category == "authentication":
                raise AuthenticationFailure("The provider rejected the API credentials.")
            result.status = ExtractionStatus.API_FAILED
            result.retryable = failure.retryable
            result.error = {
                "stage": "api_request",
                "type": "ProviderFailure",
                "category": failure.category,
                "status_code": failure.status_code,
                "message": f"Provider response classified as {failure.category}.",
            }
            return result

        # Stage 3: Validate extraction

        try:

            extraction, report = self.validator.validate(
                response=result.response,
                op_text=extraction_input.op_text,
                reply_text=extraction_input.reply_text,
            )

            result.validation_report = report.to_dict()

        except Exception as error:

            result.status = (
                ExtractionStatus.PROCESSING_FAILED
            )

            result.error = {
                "stage": "validation",
                "type": type(error).__name__,
                "message": str(error),
            }

            return result

        if not report.is_valid or extraction is None:

            result.status = (
                ExtractionStatus.VALIDATION_FAILED
            )

            result.retryable = True

            result.error = {
                "stage": "validation",
                "type": "InvalidExtraction",
                "message": "Extraction failed validation.",
            }

            return result
        
        result.extraction = extraction

        # Stage 4: Build complete feature representation

        try:

            features = build_features(
                extraction=extraction,
                configs=self.configs,
            )

            feature_vector = build_feature_vector(
                features
            )

            result.features = features

            result.feature_vector = feature_vector

        except Exception as error:

            result.status = (
                ExtractionStatus.PROCESSING_FAILED
            )

            result.error = {
                "stage": "feature_building",
                "type": type(error).__name__,
                "message": str(error),
            }

            return result

        # Stage 5: Mark successful extraction

        result.status = ExtractionStatus.SUCCESS

        return result
    
    def extract(
        self,
        extraction_input: ExtractionInput,
        model_name: str,
        phase: str,
        run_number: int,
    ) -> ExtractionResult:

        attempts = []

        max_attempts = self.max_retries + 1

        started_at = datetime.now(
            timezone.utc
        ).isoformat()
        
        user_prompt = self.prepare_user_prompt(
            extraction_input
        )
        request_prompt = user_prompt
        request_kind = "generation"
        repairs = transient_retries = 0

        for attempt_number in range(
            1,
            max_attempts + 1,
        ):

            start = time.perf_counter()

            # perform a single attempt
            result = self._extract_once(
                extraction_input=extraction_input,
                model_name=model_name,
                phase=phase,
                run_number=run_number,
                user_prompt=user_prompt,
                request_prompt=request_prompt,
            )

            elapsed = time.perf_counter() - start

            # record the completed attempt
            attempt = ExtractionAttempt(
                attempt_number=attempt_number,
                status=result.status,
                timestamp=result.timestamp,
                response=result.response,
                validation_report=result.validation_report,
                error=result.error,
                retryable=result.retryable,
                elapsed_seconds=elapsed,
                request_kind=request_kind,
                request_prompt_hash=hashlib.sha256(request_prompt.encode("utf-8")).hexdigest(),
            )

            attempts.append(attempt)

            # attach the complete history
            result.attempts = attempts.copy()

            result.attempt_count = len(attempts)

            result.timestamp = started_at

            # Condition 1: Successful extraction
            if result.is_successful:

                return result

            # Condition 2: Permanent failure
            if not result.retryable:

                return result

            # Condition 3: Retry limit reached
            if attempt_number == max_attempts:

                return result

            if self.max_validation_repairs is not None:
                if result.status == ExtractionStatus.VALIDATION_FAILED:
                    if repairs >= self.max_validation_repairs:
                        return result
                    repairs += 1
                    request_kind = "validation_repair"
                    request_prompt = build_validation_repair_prompt(
                        user_prompt, result.validation_report["errors"]
                    )
                    continue
                if transient_retries >= self.max_retries - self.max_validation_repairs:
                    return result
                transient_retries += 1
                request_kind = "transient_retry"
            else:
                request_kind = "transient_retry" if result.status == ExtractionStatus.API_FAILED else "legacy_retry"

            # Otherwise, calculate retry delay
            delay = compute_retry_delay(
                retry_number=transient_retries if self.max_validation_repairs is not None else attempt_number,
                base_delay=self.retry_delay_seconds,
            )

            attempt.retry_delay_seconds = delay

            self.sleep_fn(delay)

        raise RuntimeError(
            "Extraction loop exited unexpectedly."
        )
