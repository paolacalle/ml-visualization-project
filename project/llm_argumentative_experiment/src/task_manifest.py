"""Save and verify an exact extraction plan before batch execution."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from config_loader import config_hash
from dataset_loader import build_extraction_inputs
from extractor import hash_payload
from prompt_builder import build_user_prompt, prompt_hash
from task_builder import ExtractionTask, build_tasks


MANIFEST_SCHEMA = pa.schema([
    pa.field("discussion_id", pa.string(), nullable=False),
    pa.field("reply_id", pa.string(), nullable=False),
    pa.field("model_name", pa.string(), nullable=False),
    pa.field("phase", pa.string(), nullable=False),
    pa.field("run_number", pa.int64(), nullable=False),
    pa.field("user_prompt_hash", pa.string(), nullable=False),
])
METADATA_KEY = b"cmv_task_manifest"
MANIFEST_VERSION = 1


def artifact_hashes(configs, system_prompt, schema):
    """Return the hashes that identify an extraction protocol."""
    return {
        "config_hash": config_hash(configs),
        "system_prompt_hash": prompt_hash(system_prompt),
        "schema_hash": hash_payload(schema),
    }


def _task_rows(inputs, tasks):
    prompt_hashes = {
        (item.discussion_id, item.reply_id): prompt_hash(build_user_prompt(item.op_text, item.reply_text))
        for item in inputs
    }
    return pa.Table.from_pylist([
        {
            "discussion_id": task.extraction_input.discussion_id,
            "reply_id": task.extraction_input.reply_id,
            "model_name": task.model_name,
            "phase": task.phase,
            "run_number": task.run_number,
            "user_prompt_hash": prompt_hashes[
                task.extraction_input.discussion_id, task.extraction_input.reply_id
            ],
        }
        for task in tasks
    ], schema=MANIFEST_SCHEMA)


def _with_metadata(table, metadata):
    return table.replace_schema_metadata({
        METADATA_KEY: json.dumps(metadata, sort_keys=True).encode("utf-8"),
    })


def _read_metadata(table):
    if not table.schema.equals(MANIFEST_SCHEMA):
        raise ValueError("Unexpected task manifest columns or types.")
    encoded = (table.schema.metadata or {}).get(METADATA_KEY)
    if encoded is None:
        raise ValueError("Task manifest metadata is missing.")
    metadata = json.loads(encoded)
    if not isinstance(metadata, dict) or metadata.get("version") != MANIFEST_VERSION:
        raise ValueError("Unsupported task manifest version.")
    for field in ("phase", "inputs_path", "inputs_sha256", "config_hash", "system_prompt_hash", "schema_hash"):
        if not isinstance(metadata.get(field), str) or not metadata[field]:
            raise ValueError(f"Missing or invalid task manifest metadata: {field}.")
    return metadata


def _read_inputs(contents):
    return build_extraction_inputs(pq.ParquetFile(pa.BufferReader(contents)).read().to_pandas())


def _check_preparation_metadata(inputs_path, inputs, configs, phase):
    path = inputs_path.with_name("preparation_metadata.json")
    if not path.is_file():
        return
    metadata = json.loads(path.read_text(encoding="utf-8"))
    settings = configs["experiment"]["phases"][phase]
    sample_size = settings["sample_pairs"]
    expected = {
        "phase": phase,
        "split": settings["dataset_split"],
        "sampled_pairs": metadata["total_available_pairs"] if sample_size == "all" else sample_size,
        "unique_extraction_inputs": len(inputs),
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"Prepared dataset {field} does not match the {phase!r} plan.")


def build_task_manifest(
    inputs_path: str | Path, configs: dict, phase: str, *, system_prompt: str, schema: dict
) -> pa.Table:
    """Build a manifest from the exact bytes of a prepared Parquet input file."""
    inputs_path = Path(inputs_path).resolve()
    contents = inputs_path.read_bytes()
    inputs = _read_inputs(contents)
    tasks = build_tasks(inputs, configs, phase)
    _check_preparation_metadata(inputs_path, inputs, configs, phase)
    metadata = {
        "version": MANIFEST_VERSION,
        "phase": phase,
        "inputs_path": str(inputs_path),
        "inputs_sha256": hashlib.sha256(contents).hexdigest(),
        **artifact_hashes(configs, system_prompt, schema),
    }
    return _with_metadata(_task_rows(inputs, tasks), metadata)


def save_task_manifest(manifest: pa.Table, path: str | Path) -> None:
    """Publish a built manifest atomically and allow an identical save to be repeated."""
    path = Path(path).resolve()
    metadata = _read_metadata(manifest)
    inputs_path = Path(metadata["inputs_path"])
    if not inputs_path.is_absolute():
        raise ValueError("Build the manifest before saving it to resolve the prepared input path.")
    metadata["inputs_path"] = os.path.relpath(inputs_path, start=path.parent)
    manifest = _with_metadata(manifest, metadata)

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "task_manifest.parquet"
        pq.write_table(manifest, staged)
        try:
            os.link(staged, path)
        except FileExistsError:
            if not path.is_file():
                raise
            existing = pq.ParquetFile(path).read()
            if not existing.equals(manifest, check_metadata=True):
                raise FileExistsError(f"A different task manifest already exists at {path}.") from None


def load_task_manifest(
    path: str | Path,
    configs: dict,
    *,
    system_prompt: str,
    schema: dict,
    expected_phase: str | None = None,
) -> list[ExtractionTask]:
    """Verify the pinned artifacts and return the saved plan in execution order."""
    path = Path(path)
    manifest = pq.ParquetFile(path).read()
    metadata = _read_metadata(manifest)
    phase = metadata["phase"]
    if expected_phase is not None and phase != expected_phase:
        raise ValueError(f"Manifest phase {phase!r} does not match {expected_phase!r}.")

    for field, digest in artifact_hashes(configs, system_prompt, schema).items():
        if metadata[field] != digest:
            raise ValueError(f"Task manifest {field} does not match the current artifact.")

    contents = (path.parent / metadata["inputs_path"]).read_bytes()
    if metadata["inputs_sha256"] != hashlib.sha256(contents).hexdigest():
        raise ValueError("Prepared input file hash does not match the task manifest.")
    inputs = _read_inputs(contents)
    tasks = build_tasks(inputs, configs, phase)
    if not manifest.equals(_task_rows(inputs, tasks)):
        raise ValueError("Saved task rows do not match the prepared inputs and experiment configuration.")
    return tasks
