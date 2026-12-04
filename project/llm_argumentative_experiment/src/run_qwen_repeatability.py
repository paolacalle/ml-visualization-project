"""Repeat the direct Qwen extraction on the same 20 blinded smoke-test inputs."""

import argparse
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

from jsonschema import Draft7Validator
import pandas as pd

from .extraction import (
    DIRECT_PROMPT, DIRECT_SCHEMA, EXPERIMENT, INPUT_FIELDS, MODEL_CACHE,
    assess_direct_response,
)
from .models import qwen


SEEDS = (42, 43, 44, 45)
INPUT_PATH = EXPERIMENT / "data/input/smoke_inputs.parquet"
SMOKE_DIR = EXPERIMENT / "data/raw/qwen/smoke"
MODEL = MODEL_CACHE / "Qwen3-8B-Q4_K_M.gguf"
RUNTIME = MODEL_CACHE / "runtime/llama-b12615/llama-completion"
BASELINE = SMOKE_DIR / "direct-39fa71a047e7.json"

# The saved notebook run's input, prompt, schema, and result fingerprints.
BASELINE_HASHES = {
    "inputs": "1ef1e84a88bf17048956618e194730964fc03bc3b5018cf885d6217862441e08",
    "prompt": "77f4a7fd4cfb7bbd18a89ec199f2959f3724d8b5c26b2a64c645f357d0704150",
    "schema": "73942d7b524fdf0eca62754f5969ab2b02650d0e5d86992d67916344c5452829",
    "results": "060263067173fb32e0bf01b839511c3bc4ec454d005591085ad1e18b46688125",
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_text(path: Path, text: str) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(text, encoding="utf-8")
        staged.replace(path)


def load_baseline(input_ids: set[str]) -> dict:
    saved = json.loads(BASELINE.read_text(encoding="utf-8"))
    if set(saved) != input_ids:
        raise ValueError("The saved seed-42 run has different input IDs.")
    return {
        input_id: {
            **result,
            "raw_response": None,
            "failure_stage": "grounding" if result["validation"] == "failed" else None,
        }
        for input_id, result in saved.items()
    }


def score(row, prompt, validator, model, runtime, gpu_layers, seed) -> dict:
    try:
        raw = qwen.generate_json(row, prompt, validator.schema, model, runtime, gpu_layers, seed=seed)
    except TimeoutExpired:
        return {
            "validation": "timed_out", "failure_stage": "generation",
            "counterexample": None, "raw_response": None, "error": "Qwen exceeded the generation timeout.",
        }

    return assess_direct_response(raw, validator, row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-baseline", action="store_true", help="Reuse the saved GPU seed-42 notebook run.")
    parser.add_argument("--gpu-layers", default="auto", help="Use 0 for a fresh CPU run.")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--output-dir", type=Path, default=SMOKE_DIR / "repeatability")
    args = parser.parse_args()
    model, runtime = args.model.resolve(), args.runtime.resolve()

    inputs = pd.read_parquet(INPUT_PATH, columns=list(INPUT_FIELDS))
    if len(inputs) != 20 or inputs["input_id"].isna().any() or not inputs["input_id"].is_unique:
        raise ValueError("Expected 20 blinded rows with unique input IDs.")
    rows = inputs.to_dict("records")
    input_ids = set(inputs["input_id"])
    prompt = DIRECT_PROMPT.read_text(encoding="utf-8")
    schema = json.loads(DIRECT_SCHEMA.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)
    input_hashes = {"inputs": sha256(INPUT_PATH), "prompt": sha256(DIRECT_PROMPT), "schema": sha256(DIRECT_SCHEMA)}
    baseline = {}
    if args.reuse_baseline:
        if (model, runtime, args.gpu_layers) != (MODEL.resolve(), RUNTIME.resolve(), "auto"):
            parser.error("The saved baseline requires the original model, runtime, and automatic GPU offload.")
        if not BASELINE.is_file() or {**input_hashes, "results": sha256(BASELINE)} != BASELINE_HASHES:
            parser.error("The saved baseline artifacts do not match. Run all four seeds in a fresh output directory.")
        baseline = load_baseline(input_ids)

    manifest = {
        **input_hashes,
        "model": str(model), "model_sha256": sha256(model),
        "runtime": str(runtime), "runtime_sha256": sha256(runtime),
        "generator_sha256": sha256(Path(qwen.__file__)),
        "validator_sha256": sha256(DIRECT_SCHEMA.parents[1] / "src/extraction.py"),
        "gpu_layers": args.gpu_layers,
        "seeds": list(SEEDS),
        "baseline_sha256": BASELINE_HASHES["results"] if baseline else None,
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is using {output}.")
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            parser.error("The output directory has different run settings. Choose a fresh --output-dir.")
        write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")

        summary = []
        for seed in SEEDS:
            seed_path = output / f"seed-{seed}.json"
            results = json.loads(seed_path.read_text()) if seed_path.exists() else {}
            if set(results) - input_ids:
                raise ValueError(f"Unexpected input IDs in {seed_path}.")
            if seed == SEEDS[0] and baseline and not results:
                results = baseline
                write_text(seed_path, json.dumps(results, indent=2, ensure_ascii=False) + "\n")
                print(f"Seed {seed}: reused {len(results)} saved rows", flush=True)
            for row in rows:
                input_id = row["input_id"]
                if input_id not in results:
                    results[input_id] = score(row, prompt, validator, model, runtime, args.gpu_layers, seed)
                    write_text(seed_path, json.dumps(results, indent=2, ensure_ascii=False) + "\n")
                    print(f"Seed {seed}: {len(results)}/20 {input_id} {results[input_id]['validation']}", flush=True)
                result = results[input_id]
                summary.append({
                    "input_id": input_id,
                    "seed": seed,
                    "validation": result["validation"],
                    "failure_stage": result.get("failure_stage"),
                    "status": (result["counterexample"] or {}).get("status"),
                })
        write_text(output / "repeatability.csv", pd.DataFrame(summary).to_csv(index=False))
    print(f"Saved {len(summary)} input-by-seed results to {output}")


if __name__ == "__main__":
    main()
