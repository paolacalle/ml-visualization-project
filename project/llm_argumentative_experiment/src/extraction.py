"""Run and validate a direct extraction for one blinded smoke-test input."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError

from .models.qwen import generate_json


EXPERIMENT = Path(__file__).resolve().parents[1]
MODEL_CACHE = EXPERIMENT.parent / "data/model-cache/qwen3-8b-counterexample"
INPUT_FIELDS = ("input_id", "op_title", "op_body", "opening_reply")
DIRECT_PROMPT = EXPERIMENT / "prompts/direct_extraction.txt"
DIRECT_SCHEMA = EXPERIMENT / "schemas/extraction_schema.json"


def validate_counterexample_grounding(
    extraction: Mapping[str, Mapping[str, str | None]],
    model_input: Mapping[str, str],
) -> dict[str, list[str] | bool] | None:
    """Report exact matches for both quotes in a schema-validated result."""
    counterexample = extraction["counterexample"]
    if counterexample["status"] != "present":
        return None

    op_claim = counterexample["op_claim"]
    reply_span = counterexample["reply_span"]
    return {
        "op_claim_sources": [
            field for field in ("op_title", "op_body")
            if op_claim and op_claim.strip() and op_claim in model_input[field]
        ],
        "reply_span_matches": bool(reply_span and reply_span.strip() and reply_span in model_input["opening_reply"]),
    }


def parse_direct_response(raw: str, validator: Draft7Validator) -> dict:
    """Read one schema-validated JSON object from the Qwen response."""
    raw = raw.lstrip()
    extraction, end = json.JSONDecoder().raw_decode(raw)
    if raw[end:].strip() not in ("", "[end of text]"):
        raise ValueError("Expected a single JSON object from Qwen.")
    validator.validate(extraction)
    return extraction


def assess_direct_response(raw: str, validator: Draft7Validator, model_input: Mapping[str, str]) -> dict:
    """Keep Qwen's response and distinguish proposed evidence from a validated label."""
    try:
        extraction = parse_direct_response(raw, validator)
    except (ValidationError, ValueError) as error:
        return {
            "validation": "failed", "failure_stage": "schema", "error": str(error),
            "counterexample": None, "raw_response": raw,
        }

    grounding = validate_counterexample_grounding(extraction, model_input)
    if grounding is not None and not all(grounding.values()):
        return {
            "validation": "failed", "failure_stage": "grounding",
            "error": "One or more proposed quotes do not match the source text exactly.",
            "counterexample": None, "candidate_counterexample": extraction["counterexample"],
            "grounding": grounding, "raw_response": raw,
        }
    return {
        "validation": "passed", "failure_stage": None, "grounding": grounding,
        "raw_response": raw, **extraction,
    }


def run_direct_extraction(
    row: Mapping[str, str], model: Path, runtime: Path, gpu_layers: str = "auto", *, seed: int = 42,
) -> dict:
    """Run Qwen once and return the response with its validation findings."""
    model_input = {field: row[field] for field in INPUT_FIELDS}
    prompt = DIRECT_PROMPT.read_text(encoding="utf-8")
    schema = json.loads(DIRECT_SCHEMA.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    raw = generate_json(model_input, prompt, schema, model, runtime, gpu_layers, seed=seed)
    return assess_direct_response(raw, Draft7Validator(schema), model_input)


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
    if extraction["validation"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
