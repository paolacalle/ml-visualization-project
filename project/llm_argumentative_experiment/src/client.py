import os
import time
from datetime import datetime, timezone
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderFailure:
    category: str
    status_code: int | None
    retryable: bool = False


class AuthenticationFailure(RuntimeError):
    """Halt the batch when the provider rejects its credentials."""


def classify_provider_failure(response: dict, status_code: int | None = None) -> ProviderFailure | None:
    """Classify HTTP errors and errors embedded in a completion response."""
    raw = response.get("raw_response") or response
    choices = raw.get("choices") or []
    choice = choices[0] if choices else {}
    error = choice.get("error") or raw.get("error") or {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    code = error.get("code")
    if status_code is None and str(code).isdigit():
        status_code = int(code)
    message = f"{code} {error.get('message', '')} {error.get('metadata', {})}".casefold()
    reason = response.get("finish_reason") or choice.get("finish_reason")
    refusal = response.get("refusal") or (choice.get("message") or {}).get("refusal")

    if status_code == 401:
        return ProviderFailure("authentication", status_code)
    if reason == "content_filter" or refusal or any(marker in message for marker in (
        "inappropriate content", "content policy", "content_policy", "content moderation", "content_filter",
        "data_inspection", "data inspection",
    )):
        return ProviderFailure("moderation", status_code)
    if reason == "length":
        return ProviderFailure("truncated", status_code)
    if status_code == 429:
        return ProviderFailure("rate_limit", status_code, retryable=True)
    if status_code == 408 or (status_code is not None and 500 <= status_code <= 599):
        return ProviderFailure("transient_provider", status_code, retryable=True)
    if status_code is not None or error or reason == "error":
        return ProviderFailure("provider_error", status_code)
    return None

def build_generation_schema(schema: dict) -> dict:
    """
    Create an API-compatible schema without modifying
    the original local validation schema.
    """

    unsupported_keywords = {
        "$schema",
        "uniqueItems",
    }

    def clean(value):
        if isinstance(value, dict):
            return {
                key: clean(item)
                for key, item in value.items()
                if key not in unsupported_keywords
            }

        if isinstance(value, list):
            return [clean(item) for item in value]

        return value

    return clean(schema)

class ExtractionClient:

    def __init__(self, configs: dict, *, schema: dict | None = None):

        load_dotenv()

        self.config = configs["models"]

        provider = self.config["provider"]

        api_key = os.getenv(provider["api_key_env"])

        if not api_key:
            raise ValueError("API key not found.")

        self.client = OpenAI(
            api_key=api_key,
            base_url=provider["base_url"],
            max_retries=0,
            
            # timeout is set to 180 seconds to accommodate 
            # for longer processing times
            timeout=180.0,
        )
        
        
        if schema is None:
            schema_path = Path(__file__).resolve().parents[1] / "schemas" / "extraction.json"
            with schema_path.open(encoding="utf-8") as f:
                schema = json.load(f)
        self.extraction_schema = schema
        self.generation_schema = build_generation_schema(schema)
        
    def build_request(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:

        model = self.config["models"][model_name]
        defaults = self.config["defaults"]

        if not model.get("enabled", False):
            raise ValueError(f"Model disabled: {model_name}")

        parameters = model.get("parameters", {}).copy()

        reasoning_enabled = parameters.pop(
            "reasoning_enabled",
            None,
        )

        reasoning_effort = parameters.pop(
            "reasoning_effort",
            None,
        )

        extra_body = {
            "provider": {
                "allow_fallbacks": defaults["allow_fallbacks"],
                "require_parameters": True,
            }
        }
        if "provider_only" in defaults:
            extra_body["provider"]["only"] = defaults["provider_only"]

        reasoning = {}

        if reasoning_enabled is not None:
            reasoning["enabled"] = reasoning_enabled

        if reasoning_effort is not None:
            reasoning["effort"] = reasoning_effort

        if reasoning:
            extra_body["reasoning"] = reasoning

        return {
            "model": model["model_id"],
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "max_tokens": defaults["max_tokens"],
            "response_format": self.build_response_format(
                model_name
            ),
            "extra_body": extra_body,
            **parameters,
        }
        
    def extract(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        
        """extracts information from a user prompt using the specified model and system prompt."""

        request = self.build_request(
            model_name,
            system_prompt,
            user_prompt,
        )

        timestamp = datetime.now(timezone.utc).isoformat()

        start = time.perf_counter()

        response = self.client.chat.completions.create(
            **request
        )

        latency = time.perf_counter() - start

        raw_response = response.model_dump()

        choice = response.choices[0] if response.choices else None
        message = choice.message if choice is not None else None
        
        generation_schema = (
            request["response_format"]
            .get("json_schema", {})
            .get("schema")
        )

        schema_hash = (
            hashlib.sha256(
                json.dumps(
                    generation_schema,
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            if generation_schema is not None
            else None
        )

        return {
            "model_name": model_name,
            "requested_model": request["model"],
            "returned_model": response.model,
            "response_id": response.id,
            "provider": raw_response.get("provider"),
            "timestamp": timestamp,
            "latency_seconds": latency,
            "finish_reason": choice.finish_reason if choice is not None else None,
            "content": message.content if message is not None else None,
            "refusal": getattr(message, "refusal", None),
            "usage": raw_response.get("usage"),
            "raw_response": raw_response,
            "response_format": request["response_format"]["type"],
            "generation_schema_hash": schema_hash,
        }
        
    def build_response_format(
        self,
        model_name: str,
    ) -> dict:

        defaults = self.config["defaults"]
        model = self.config["models"][model_name]

        mode = model.get(
            "response_format",
            defaults.get("response_format", "json_object")
        )

        if mode == "json_object":
            return {
                "type": "json_object"
            }

        if mode == "json_schema":
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "argumentative_extraction",
                    "strict": defaults.get(
                        "strict_schema", True
                    ),
                    "schema": self.generation_schema,
                },
            }

        raise ValueError(
            f"Unsupported response format: {mode}"
        )
        
