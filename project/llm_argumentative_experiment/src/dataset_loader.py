"""Prepare frozen ChangeMyView training pairs for argumentative extraction."""

import argparse
import hashlib
import json
from numbers import Integral
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.dataset as ds

from extractor import ExtractionInput


EXPERIMENT = Path(__file__).resolve().parents[1]
PROCESSED = EXPERIMENT.parent / "data" / "processed"
DEFAULT_PAIRS = PROCESSED / "linguistic-features" / "training_pair_assignments.parquet"
DEFAULT_TEXT_ROOT = PROCESSED / "cmv-text" / "v1"
DEFAULT_MANIFESTS = EXPERIMENT / "data" / "manifests"
PHASE_SIZES = {"smoke_test": 10, "pilot": 100, "full": None}

ASSIGNMENT_COLUMNS = ["pair_id", "post_id", "a_comment_id", "b_comment_id", "a_wins"]
MANIFEST_COLUMNS = ["pair_id", "discussion_id", "winning_reply_id", "losing_reply_id"]
PAIR_COLUMNS = [
    "pair_id", "discussion_id", "op_text",
    "winning_reply_id", "winning_reply_text", "losing_reply_id", "losing_reply_text",
]
REPLY_COLUMNS = ["reply_id", "discussion_id", "op_text", "reply_text"]
REPLY_KEY = ["discussion_id", "reply_id"]
TEXT_TABLES = {
    "posts": ["post_id", "title", "body"],
    "comments": ["comment_id", "post_id", "body"],
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a pair file, preserving text and string identifiers."""
    path = Path(path)
    match path.suffix.lower():
        case ".parquet":
            return pd.read_parquet(path)
        case ".csv":
            return pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
        case ".jsonl":
            records = []
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(f"Expected an object on line {line_number} in {path}.")
                    records.append(record)
            return pd.DataFrame.from_records(records)
        case _:
            raise ValueError(f"Unsupported pair file format: {path.suffix!r}")


def _require_columns(frame, columns):
    if not frame.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")


def _require_values(frame, columns, predicate, description):
    for column in columns:
        invalid = frame.loc[~frame[column].map(predicate).astype(bool), column]
        if not invalid.empty:
            raise ValueError(f"Invalid {description} in {column} at row {invalid.index[0]!r}.")


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def _is_identifier(value):
    return _has_text(value) and value == value.strip()


def _is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _standardize_ids(frame, columns):
    _require_values(
        frame, columns, lambda value: _is_identifier(value) or _is_integer(value), "identifier"
    )
    return frame.astype(dict.fromkeys(columns, "string"))


def _training_shards(text_root, table):
    directory = Path(text_root) / table / "split=train"
    shards = sorted(directory.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No training text shards found in {directory}")
    return shards


def _read_training_text(text_root, table, ids):
    columns = TEXT_TABLES[table]
    key = columns[0]
    shards = _training_shards(text_root, table)
    dataset = ds.dataset(shards, format="parquet")
    rows = dataset.to_table(columns=columns, filter=ds.field(key).isin(sorted(ids))).to_pylist()
    indexed = {}
    for row in rows:
        identifier = row[key]
        if identifier in indexed:
            raise ValueError(f"Duplicate {key} in training text: {identifier!r}.")
        indexed[identifier] = row
    missing = ids - indexed.keys()
    if missing:
        raise ValueError(f"Missing training text for {key}: {min(missing)!r}.")
    return indexed


def standardize_pairs(pairs: pd.DataFrame, *, text_root: str | Path = DEFAULT_TEXT_ROOT) -> pd.DataFrame:
    """Map frozen A/B assignments and join the original training post and comment bodies."""
    if set(PAIR_COLUMNS).issubset(pairs.columns):
        _require_columns(pairs, PAIR_COLUMNS)
        return _standardize_ids(pairs[PAIR_COLUMNS], MANIFEST_COLUMNS)

    _require_columns(pairs, ASSIGNMENT_COLUMNS)
    pairs = _standardize_ids(pairs[ASSIGNMENT_COLUMNS], ASSIGNMENT_COLUMNS[:-1])
    _require_values(
        pairs, ["a_wins"],
        lambda value: (_is_integer(value) and value in (0, 1))
        or (isinstance(value, str) and value in ("0", "1")),
        "outcome (expected 0 or 1)",
    )

    posts = _read_training_text(text_root, "posts", set(pairs["post_id"]))
    reply_ids = set(pairs["a_comment_id"]) | set(pairs["b_comment_id"])
    comments = _read_training_text(text_root, "comments", reply_ids)
    records = []
    for pair in pairs.itertuples(index=False):
        post = posts[pair.post_id]
        winner, loser = pair.a_comment_id, pair.b_comment_id
        if int(pair.a_wins) == 0:
            winner, loser = loser, winner
        for reply_id in (winner, loser):
            if comments[reply_id]["post_id"] != pair.post_id:
                raise ValueError(
                    f"Reply {reply_id!r} does not belong to discussion {pair.post_id!r} "
                    f"for pair {pair.pair_id!r}."
                )

        # Empty fields contribute no separator. Whitespace inside a field is preserved.
        op_text = "\n\n".join(text for text in (post["title"], post["body"]) if text)
        records.append({
            "pair_id": pair.pair_id,
            "discussion_id": pair.post_id,
            "op_text": op_text,
            "winning_reply_id": winner,
            "winning_reply_text": comments[winner]["body"],
            "losing_reply_id": loser,
            "losing_reply_text": comments[loser]["body"],
        })
    return pd.DataFrame.from_records(records, columns=PAIR_COLUMNS)


def validate_pairs(pairs: pd.DataFrame) -> None:
    """Check the entire standardized cohort before drawing a sample."""
    _require_columns(pairs, PAIR_COLUMNS)
    _require_values(pairs, MANIFEST_COLUMNS, _is_identifier, "identifier")
    _require_values(pairs, ["op_text", "winning_reply_text", "losing_reply_text"], _has_text, "text")
    repeated = pairs.loc[pairs["pair_id"].duplicated(), "pair_id"]
    if not repeated.empty:
        raise ValueError(f"Duplicate pair ID: {repeated.iloc[0]!r}.")
    same_reply = pairs.loc[pairs["winning_reply_id"] == pairs["losing_reply_id"], "pair_id"]
    if not same_reply.empty:
        raise ValueError(f"Winner and loser are the same reply in pair {same_reply.iloc[0]!r}.")
    validate_replies(build_reply_dataset(pairs))


def sample_pairs(pairs: pd.DataFrame, sample_size: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Sample whole pairs in stable order using a separate random stream for each sample size."""
    ordered = pairs.sort_values("pair_id", ignore_index=True)
    if sample_size is None:
        return ordered
    if not _is_integer(sample_size) or not 0 <= sample_size <= len(pairs):
        raise ValueError(f"Sample size must be an integer between 0 and {len(pairs)}, or None.")
    if not _is_integer(seed):
        raise ValueError("Sample seed must be an integer.")
    positions = Random(f"{seed}:{sample_size}").sample(range(len(ordered)), sample_size)
    return ordered.iloc[sorted(positions)].reset_index(drop=True)


def build_pair_manifest(pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep the pair IDs and outcomes for reconstructing pairs during evaluation."""
    return pairs[MANIFEST_COLUMNS].copy()


def build_reply_dataset(pairs: pd.DataFrame) -> pd.DataFrame:
    """Expand each pair into two reply records using the extraction schema."""
    sides = []
    for side in ("winning", "losing"):
        rename = {f"{side}_reply_id": "reply_id", f"{side}_reply_text": "reply_text"}
        sides.append(pairs[["discussion_id", "op_text", *rename]].rename(columns=rename))
    return pd.concat(sides, ignore_index=True)[REPLY_COLUMNS]


def validate_replies(replies: pd.DataFrame) -> None:
    """Reject additional fields and conflicting text or discussion membership."""
    _require_columns(replies, REPLY_COLUMNS)
    extra = set(replies.columns) - set(REPLY_COLUMNS)
    if extra:
        raise ValueError(f"Unexpected extraction fields: {', '.join(sorted(extra))}")
    _require_values(replies, REPLY_KEY, _is_identifier, "identifier")
    _require_values(replies, ["op_text", "reply_text"], _has_text, "text")

    checks = [
        ("discussion_id", "op_text"),
        ("reply_id", "discussion_id"),
        ("reply_id", "reply_text"),
    ]
    for key, field in checks:
        distinct = replies[[key, field]].drop_duplicates()
        conflicting = distinct.loc[distinct[key].duplicated(), key]
        if not conflicting.empty:
            raise ValueError(f"Conflicting {field} for {key} {conflicting.iloc[0]!r}.")


def deduplicate_replies(replies: pd.DataFrame) -> pd.DataFrame:
    """Keep one reply per verified discussion and sort independently of outcome."""
    validate_replies(replies)
    return replies.drop_duplicates(REPLY_KEY).sort_values(REPLY_KEY, ignore_index=True)


def build_extraction_inputs(replies: pd.DataFrame) -> list[ExtractionInput]:
    """Construct the extractor's existing input objects from unique reply records."""
    validate_replies(replies)
    if replies.duplicated(REPLY_KEY).any():
        raise ValueError("Extraction inputs must contain unique discussion and reply IDs.")
    return [ExtractionInput(**row) for row in replies.to_dict("records")]


def summarize_dataset(pairs, sampled_pairs, replies, *, phase, seed):
    """Report counts for a validated sample and its deduplicated replies."""
    reply_count = 2 * len(sampled_pairs)
    return {
        "split": "train",
        "phase": phase,
        "random_seed": seed,
        "total_available_pairs": len(pairs),
        "sampled_pairs": len(sampled_pairs),
        "sampled_discussions": sampled_pairs["discussion_id"].nunique(),
        "replies_before_deduplication": reply_count,
        "unique_extraction_inputs": len(replies),
        "duplicates_removed": reply_count - len(replies),
        "missing_text_count": 0,
        "conflicting_reply_count": 0,
    }


def save_prepared_dataset(output_dir, manifest, replies, metadata):
    """Publish the Parquet files and metadata together in a phase directory."""
    validate_replies(replies)
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        manifest[MANIFEST_COLUMNS].to_parquet(stage / "pair_manifest.parquet", index=False)
        replies[REPLY_COLUMNS].to_parquet(stage / "extraction_inputs.parquet", index=False)
        (stage / "preparation_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        try:
            stage.rename(output_dir)
        except OSError:
            if output_dir.is_dir() and all(
                (output_dir / file.name).is_file()
                and _sha256(file) == _sha256(output_dir / file.name)
                for file in stage.iterdir()
            ):
                return
            raise


def _sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_dataset(
    pair_path: str | Path = DEFAULT_PAIRS,
    *,
    text_root: str | Path = DEFAULT_TEXT_ROOT,
    phase: str = "smoke_test",
    seed: int = 42,
    output_dir: str | Path | None = None,
    excluded_discussions: frozenset[str] = frozenset(),
) -> tuple[list[ExtractionInput], pd.DataFrame, dict]:
    """Prepare one phase and optionally save its artifacts. Return inputs, manifest, and metadata."""
    if phase not in PHASE_SIZES:
        raise ValueError(f"Unknown dataset preparation phase: {phase!r}.")
    raw_pairs = load_dataset(pair_path)
    pairs = standardize_pairs(raw_pairs, text_root=text_root)
    validate_pairs(pairs)
    size = PHASE_SIZES[phase]
    eligible = pairs.loc[~pairs["discussion_id"].isin(excluded_discussions)]
    sampled = sample_pairs(eligible, sample_size=size, seed=seed)
    manifest = build_pair_manifest(sampled)
    replies = deduplicate_replies(build_reply_dataset(sampled))
    inputs = build_extraction_inputs(replies)
    metadata = summarize_dataset(pairs, sampled, replies, phase=phase, seed=int(seed) if size else None)

    if excluded_discussions:
        metadata["excluded_discussions"] = sorted(excluded_discussions)
        metadata["excluded_pairs"] = len(pairs) - len(eligible)
        metadata["eligible_pairs"] = len(eligible)

    smoke_size, pilot_size = PHASE_SIZES["smoke_test"], PHASE_SIZES["pilot"]
    if size is not None and len(pairs) >= pilot_size:
        other_size = pilot_size if phase == "smoke_test" else smoke_size
        other = sample_pairs(pairs, sample_size=other_size, seed=seed)
        metadata["smoke_pilot_overlap_pairs"] = len(set(sampled["pair_id"]) & set(other["pair_id"]))

    metadata["pair_source"] = {"path": str(pair_path), "sha256": _sha256(pair_path)}
    if not set(PAIR_COLUMNS).issubset(raw_pairs.columns):
        metadata["text_source"] = {
            "root": str(text_root),
            "training_shard_sha256": {
                shard.relative_to(text_root).as_posix(): _sha256(shard)
                for table in TEXT_TABLES
                for shard in _training_shards(text_root, table)
            },
        }
    if output_dir is not None:
        save_prepared_dataset(output_dir, manifest, replies, metadata)
    return inputs, manifest, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASE_SIZES, default="smoke_test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--text-root", type=Path, default=DEFAULT_TEXT_ROOT)
    parser.add_argument("--output-dir", type=Path, help="Destination for this phase's three files.")
    args = parser.parse_args()
    output_dir = args.output_dir or DEFAULT_MANIFESTS / args.phase
    _, _, metadata = prepare_dataset(
        args.pairs, text_root=args.text_root, phase=args.phase, seed=args.seed, output_dir=output_dir
    )
    print(f"Prepared {metadata['sampled_pairs']} pairs and "
          f"{metadata['unique_extraction_inputs']} extraction inputs in {output_dir}")


if __name__ == "__main__":
    main()
