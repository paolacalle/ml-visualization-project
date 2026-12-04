"""Local Qwen3 structured generation through llama-completion."""

from collections.abc import Mapping
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def generate_json(
    model_input: Mapping[str, str],
    instructions: str,
    schema: dict,
    model: Path,
    runtime: Path,
    gpu_layers: str,
    *,
    seed: int = 42,
) -> str:
    """Generate one response using the local counterexample pilot's decoding settings."""
    
    if not model.is_file() or not runtime.is_file():
        raise FileNotFoundError("Pass the Qwen GGUF file and llama-completion executable.")

    # escape the opening character of Qwen chat tokens within the JSON user message.
    source = json.dumps(model_input, ensure_ascii=False).replace("<", "\\u003c")
    prompt = (
        f"<|im_start|>system\n{instructions.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{source}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    
    with TemporaryDirectory() as directory:
        prompt_path = Path(directory) / "prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        command = [
            str(runtime), "-m", str(model), "-f", str(prompt_path),
            "-no-cnv", "--no-display-prompt", "--no-context-shift", "--no-warmup",
            "--simple-io", "--no-escape", "--offline",
            "-c", "16384", "-n", "384", "-ngl", gpu_layers, "-t", "6",
            "--seed", str(seed), "--temp", "0.2", "--json-schema", json.dumps(schema),
        ]
        if gpu_layers == "0":
            command.extend(["--device", "none", "--fit", "off", "--no-kv-offload", "--no-op-offload"])
        result = subprocess.run(
            command, capture_output=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=240,
        )
        
    if result.returncode:
        raise RuntimeError(f"llama-completion exited with {result.returncode}:\n{result.stderr[-1800:]}")
    return result.stdout
