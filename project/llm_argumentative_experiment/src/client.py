import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import OpenAI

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

        extra_body = {
            "provider": {
                "allow_fallbacks": defaults["allow_fallbacks"],
            }
        }
        
        if "reasoning_effort" in parameters:
            extra_body["reasoning"] = {
                "effort": parameters["reasoning_effort"]
            }

        if reasoning_enabled is not None:
            extra_body["reasoning"] = {
                "enabled": reasoning_enabled,
            }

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
            "response_format": {
                "type": defaults["response_format"],
            },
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
        }