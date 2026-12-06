import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from config_loader import load_configs
from config_validator import validate_configs
from prompt_builder import (
    build_system_prompt,
    build_user_prompt,
)

from client import ExtractionClient

op_text = """
College education should not be free because it
would increase government spending and place an
unfair burden on taxpayers.
""".strip()

reply_text = """
I understand your concern about the financial
burden on taxpayers.

However, reducing student debt could increase
consumer spending and economic growth.

My sister was unable to attend college because
she could not afford tuition.

Rather than viewing education solely as a
government expense, consider it a long-term
investment in human capital.
""".strip()


configs = load_configs(ROOT / "config")
validate_configs(configs)

system_prompt = build_system_prompt(configs)

user_prompt = build_user_prompt(
    op_text,
    reply_text,
)

print("System prompt length:", len(system_prompt))
print("User prompt:", repr(user_prompt))

parsed_input = json.loads(user_prompt)

assert parsed_input["op"].strip()
assert parsed_input["reply"].strip()

client = ExtractionClient(configs)

output_dir = ROOT / "experiments" / "connection_test"
output_dir.mkdir(parents=True, exist_ok=True)

for model_name in ["gpt"]:

    print(f"\nTesting {model_name}...")

    try:
        result = client.extract(
            model_name,
            system_prompt,
            user_prompt,
        )

        output_path = output_dir / f"{model_name}_V3-improve-reasoning.json"

        output_path.write_text(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("Model:", result["returned_model"])
        print("Provider:", result["provider"])
        print("Latency:", result["latency_seconds"])
        print("Finish reason:", result["finish_reason"])
        print("Usage:", result["usage"])
        print("Saved to:", output_path)

    except Exception as e:
        print(f"Extraction failed: {e}")

        if hasattr(e, "status_code"):
            print("Status code:", e.status_code)

        if hasattr(e, "body"):
            print(
                "Error body:",
                json.dumps(e.body, indent=2, default=str)
            )