"""Run and validate a direct extraction for one blinded smoke-test input."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

from jsonschema import Draft7Validator

from .models.qwen import generate_json


EXPERIMENT = Path(__file__).resolve().parents[1]
MODEL_CACHE = EXPERIMENT.parent / "data/model-cache/qwen3-8b-counterexample"
INPUT_FIELDS = ("input_id", "op_title", "op_body", "opening_reply")
DIRECT_PROMPT = EXPERIMENT / "prompts/direct_extraction.txt"
DIRECT_SCHEMA = EXPERIMENT / "schemas/extraction_schema.json"


def validate_counterexample_grounding(
    extraction: Mapping[str, Mapping[str, str | None]],
    model_input: Mapping[str, str],
) -> None:
    """Raise ValueError if a schema-validated result has ungrounded quotes."""
    counterexample = extraction["counterexample"]
    if counterexample["status"] != "present":
        return

    op_claim = counterexample["op_claim"]
    op_sources = (model_input["op_title"], model_input["op_body"])
    if not op_claim or not op_claim.strip() or not any(op_claim in text for text in op_sources):
        raise ValueError("op_claim must be an exact quote from the OP title or body.")

    reply_span = counterexample["reply_span"]
    if not reply_span or not reply_span.strip() or reply_span not in model_input["opening_reply"]:
        raise ValueError("reply_span must be an exact quote from the opening reply.")


def parse_direct_response(raw: str, validator: Draft7Validator) -> dict:
    """Read one schema-validated JSON object from the Qwen response."""
    raw = raw.lstrip()
    extraction, end = json.JSONDecoder().raw_decode(raw)
    if raw[end:].strip() not in ("", "[end of text]"):
        raise ValueError("Expected a single JSON object from Qwen.")
    validator.validate(extraction)
    return extraction


def run_direct_extraction(
    row: Mapping[str, str], model: Path, runtime: Path, gpu_layers: str = "auto", *, seed: int = 42,
) -> dict:
    """Run Qwen once and return the result after schema and grounding checks."""
    model_input = {field: row[field] for field in INPUT_FIELDS}
    prompt = DIRECT_PROMPT.read_text(encoding="utf-8")
    schema = json.loads(DIRECT_SCHEMA.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    raw = generate_json(model_input, prompt, schema, model, runtime, gpu_layers, seed=seed)
    extraction = parse_direct_response(raw, Draft7Validator(schema))
    validate_counterexample_grounding(extraction, model_input)
    return extraction


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-id", default="S001")
    parser.add_argument("--model", type=Path, default=MODEL_CACHE / "Qwen3-8B-Q4_K_M.gguf")
    parser.add_argument("--runtime", type=Path, default=MODEL_CACHE / "runtime/llama-b12615/llama-completion")
    parser.add_argument("--gpu-layers", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    inputs = pd.read_parquet(EXPERIMENT / "data/input/smoke_inputs.parquet", columns=list(INPUT_FIELDS))
    selected = inputs.loc[inputs["input_id"].eq(args.input_id)]
    if len(selected) != 1:
        parser.error(f"Expected exactly one blinded input with ID {args.input_id!r}.")
    extraction = run_direct_extraction(
        selected.iloc[0].to_dict(), args.model.resolve(), args.runtime.resolve(), args.gpu_layers,
        seed=args.seed,
    )
    print(json.dumps({"input_id": args.input_id, **extraction}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
