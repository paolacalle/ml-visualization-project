"""Freeze the V2 extraction protocol and prepare the matched training pilot."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "data" / "results"
PILOT = RESULTS / "pilot"
SMOKE = RESULTS / "smoke_v2" / "smoke"
sys.path.insert(0, str(EXPERIMENT / "src"))

from config_loader import load_configs
from config_validator import validate_configs
from dataset_loader import prepare_dataset
from task_manifest import artifact_hashes, build_task_manifest, load_task_manifest, save_task_manifest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_files():
    files = [
        EXPERIMENT / "prompts/system_v3.txt",
        EXPERIMENT / "schemas/extraction_v3.json",
        EXPERIMENT / "scripts/run_experiment.py",
    ]
    files.extend((EXPERIMENT / "config").glob("*.yaml"))
    modules = (
        "batch_runner", "budget", "client", "config_loader", "config_validator", "dataset_loader",
        "extractor", "feature_builder", "graph_features", "normalizer", "prompt_builder", "runner",
        "schema_builder", "storage", "task_builder", "task_manifest", "validator",
    )
    files.extend(EXPERIMENT / "src" / f"{name}.py" for name in modules)
    return {path.relative_to(EXPERIMENT).as_posix(): path for path in sorted(files)}


def verify_snapshot(protocol):
    hashes = json.loads((protocol / "file_hashes.json").read_text())
    for relative_path, expected in hashes.items():
        if digest(protocol / relative_path) != expected:
            raise ValueError(f"Frozen pilot file has changed: {relative_path}")
    return hashes


def freeze_protocol(destination, files):
    wanted = {name: digest(source) for name, source in files.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        snapshot = Path(temporary) / "protocol"
        for name, source in files.items():
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        (snapshot / "file_hashes.json").write_text(json.dumps(wanted, indent=2) + "\n")
        try:
            snapshot.rename(destination)
        except OSError:
            if verify_snapshot(destination) != wanted:
                raise ValueError(f"Existing snapshot differs: {destination}") from None


def prepare(output):
    protocol = output / "protocol"
    prepared = output / "prepared"
    path = output / "task_manifest.parquet"
    configs = load_configs(EXPERIMENT / "config")
    smoke_configs = load_configs(SMOKE / "config")
    validate_configs(configs)
    experiment = configs["experiment"]
    smoke_experiment = smoke_configs["experiment"]
    assert experiment["phases"]["pilot"] == {
        "dataset_split": "train", "sample_pairs": 100, "runs_per_model": 7,
    }
    assert experiment["experiment"]["seed"] == 42
    assert experiment["extraction"]["models"] == ["gpt", "gemini"]
    assert not configs["models"]["models"]["qwen"]["enabled"]
    for setting in ("execution", "extraction"):
        assert experiment[setting] == smoke_experiment[setting], setting
    for name in ("features", "components", "relationships"):
        assert configs[name] == smoke_configs[name], name
    for name in ("gpt", "gemini"):
        assert configs["models"]["models"][name] == smoke_configs["models"]["models"][name]
    for name in ("defaults", "provider"):
        assert configs["models"][name] == smoke_configs["models"][name]

    artifacts = {
        "system_prompt": (EXPERIMENT / "prompts/system_v3.txt").read_text(),
        "schema": json.loads((EXPERIMENT / "schemas/extraction_v3.json").read_text()),
    }
    load_task_manifest(
        SMOKE / "task_manifest.parquet", smoke_configs, expected_phase="smoke_test", **artifacts,
    )
    smoke_manifests = [
        SMOKE / "pair_manifest.parquet",
        RESULTS / "smoke_v1_baseline/prepared/pair_manifest.parquet",
    ]
    excluded = frozenset(
        discussion
        for manifest in smoke_manifests
        for discussion in pd.read_parquet(manifest, columns=["discussion_id"])["discussion_id"]
    )
    inputs, pairs, metadata = prepare_dataset(
        phase="pilot", seed=42, output_dir=prepared, excluded_discussions=excluded,
    )
    assert len(pairs) == 100 and not (set(pairs["discussion_id"]) & excluded)
    manifest = build_task_manifest(prepared / "extraction_inputs.parquet", configs, "pilot", **artifacts)
    assert manifest.num_rows == 14 * len(inputs)
    save_task_manifest(manifest, path)
    freeze_protocol(protocol, protocol_files())
    return {
        **metadata,
        "tasks": manifest.num_rows,
        "models": experiment["extraction"]["models"],
        "runs_per_model": 7,
        **artifact_hashes(configs, **artifacts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    print(json.dumps(prepare(parser.parse_args().output), indent=2))
