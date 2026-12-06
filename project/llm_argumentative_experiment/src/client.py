import os
import time
from datetime import datetime, timezone
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import hashlib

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

    def __init__(self, configs: dict):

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
        
        
        # Load the extraction schema from the schemas directory
        root = Path(__file__).resolve().parent.parent

        schema_path = root / "schemas" / "extraction.json"

        with schema_path.open("r", encoding="utf-8") as f:
            self.extraction_schema = json.load(f)
        
        self.generation_schema = build_generation_schema(
            self.extraction_schema
        )
        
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

        choice = response.choices[0]
        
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
            "finish_reason": choice.finish_reason,
            "content": choice.message.content,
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
        
