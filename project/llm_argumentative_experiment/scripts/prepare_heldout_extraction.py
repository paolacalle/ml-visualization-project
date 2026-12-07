"""Audit the official CMV holdout and build its label-free, offline extraction plan."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml
from tokenizers import Tokenizer

from prepare_full_training import FULL, ROUTES, RUNS, identity, load_protocol
from prepare_pilot import RESULTS, freeze_protocol, verify_snapshot
from dataset_loader import REPLY_COLUMNS, REPLY_KEY, deduplicate_replies
from evaluate_predictive_pilot import input_fingerprint, paired
from task_manifest import artifact_hashes, build_task_manifest, load_task_manifest, save_task_manifest

HELDOUT = RESULTS / "heldout"
PHASE = "heldout"
TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_table(root, manifest, relative, columns, files, *, ids=None):
    shards = sorted((row for row in manifest["files"] if row["path"].startswith(relative + "/")),
                    key=lambda row: row["path"])
    paths = []
    for row in shards:
        path = root / row["path"]
        if path not in files:
            files[path] = input_fingerprint(path)
        if files[path] != row["sha256"]:
            raise ValueError(f"Published snapshot shard changed: {path}")
        paths.append(path)
    source = ds.dataset(paths, format="parquet")
    filt = None if ids is None else ds.field(columns[0]).isin(sorted(ids))
    return source.to_table(columns=columns, filter=filt).to_pandas()


def pair_openings(builder, meta, split, files):
    def read(table, fields):
        return checked_table(builder.METADATA, meta, f"{table}/split={split}", fields, files)
    pairs = read("pairs", ["pair_id", "post_id"])
    threads = read("threads", ["thread_id", "pair_id", "post_id"])
    opening = read("thread_comments", ["thread_id", "comment_id", "post_id", "position"])
    duplicates = {
        "pair_id": int(pairs["pair_id"].duplicated().sum()), "thread_id": int(threads["thread_id"].duplicated().sum()),
        "opening_thread_id": int(opening.loc[opening["position"].eq(0), "thread_id"].duplicated().sum()),
    }
    if any(duplicates.values()):
        raise ValueError(f"Ambiguous published opening identities in {split}: {duplicates}")
    opening = threads.merge(opening.loc[opening["position"].eq(0)], on="thread_id", how="left",
                            suffixes=("", "_opening"), validate="one_to_one")
    opening = opening.merge(pairs, on="pair_id", suffixes=("", "_pair"), validate="many_to_one")
    known = opening["comment_id"].notna()
    if not opening.loc[known, "post_id"].eq(opening.loc[known, "post_id_opening"]).all() or not (
            opening["post_id"].eq(opening["post_id_pair"]).all()):
        raise ValueError("Published OP, thread and opening IDs disagree.")
    return pairs, opening, duplicates


def raw_inputs(builder, meta, text, split, pairs, opening_ids, fingerprints):
    posts = checked_table(builder.TEXT, text, f"posts/split={split}", ["post_id", "title", "body"],
                          fingerprints, ids=set(pairs["post_id"]))
    replies = checked_table(builder.TEXT, text, f"comments/split={split}", ["comment_id", "post_id", "body"],
                            fingerprints, ids=opening_ids)
    if posts["post_id"].duplicated().any() or replies["comment_id"].duplicated().any():
        raise ValueError(f"Duplicate raw text records in {split}.")
    # Same rendering as dataset_loader.standardize_pairs. Raw fields retain internal whitespace.
    posts["op_text"] = ["\n\n".join(value for value in row if value)
                        for row in posts[["title", "body"]].itertuples(index=False, name=None)]
    inputs = replies.rename(columns={"comment_id": "reply_id", "body": "reply_text", "post_id": "discussion_id"})
    inputs = inputs.merge(posts[["post_id", "op_text"]].rename(columns={"post_id": "discussion_id"}),
                          on="discussion_id", how="left", validate="many_to_one")[REPLY_COLUMNS]
    return posts, inputs


def side_rows(pairs, opening, replies, builder, meta, files):
    ids = set(opening["comment_id"].dropna())
    commentary = checked_table(builder.METADATA, meta, "comments/split=heldout",
                               ["comment_id", "post_id", "original_parent_id", "created_utc"], files, ids=ids)
    posts = checked_table(builder.METADATA, meta, "posts/split=heldout", ["post_id", "created_utc"],
                          files, ids=set(pairs["post_id"]))
    if commentary["comment_id"].duplicated().any() or posts["post_id"].duplicated().any():
        raise ValueError("Duplicate held-out metadata prevents unambiguous reconstruction.")
    commentary = commentary.set_index("comment_id")
    post_times = posts.set_index("post_id")["created_utc"]
    data = replies.set_index("reply_id")
    counts = data["reply_text"].map(builder.opening_word_count)
    by_pair = opening.groupby("pair_id")["comment_id"].apply(list)
    excluded, records = Counter(), []
    for pair in pairs.sort_values("pair_id").itertuples(index=False):
        sides = by_pair.get(pair.pair_id, [])
        if len(sides) != 2 or any(pd.isna(side) for side in sides) or len(set(sides)) != 2:
            excluded["missing_or_repeated_opening"] += 1
            continue
        if any(side not in commentary.index or commentary.at[side, "post_id"] != pair.post_id
               or pd.isna(commentary.at[side, "original_parent_id"])
               or commentary.at[side, "original_parent_id"] != pair.post_id for side in sides):
            excluded["opening_not_verified_top_level"] += 1
            continue
        if any(side not in data.index or pd.isna(counts.at[side]) or
               not isinstance(data.at[side, "op_text"], str) or not data.at[side, "op_text"].strip()
               for side in sides):
            excluded["missing_or_unusable_text"] += 1
            continue
        if any(data.at[side, "discussion_id"] != pair.post_id for side in sides):
            raise ValueError("Reply text belongs to the wrong OP.")
        a, b = sorted(sides)
        wa, wb = int(counts[a]), int(counts[b])
        regime = "short_short" if max(wa, wb) < 100 else "long_long" if min(wa, wb) >= 100 else "mixed"
        records.append({
            "pair_id": pair.pair_id, "post_id": pair.post_id, "a_comment_id": a, "b_comment_id": b,
            "a_word_count": wa, "b_word_count": wb, "length_regime": regime,
        })
    delays = ((commentary["created_utc"] - commentary["post_id"].map(post_times)) / 60).rename("reply_delay_minutes")
    return pd.DataFrame(records), delays.where(delays.ge(0)), dict(excluded)


def lengths(frame, text, tokenizer):
    words = frame[text].map(lambda value: len(value.split()))
    tokens = pd.Series([len(item.ids) for item in tokenizer.encode_batch(frame[text].tolist(), add_special_tokens=False)])
    return {"raw_words": words.describe(percentiles=[.05, .25, .5, .75, .95]).to_dict(),
            "wordpiece_token_proxy": tokens.describe(percentiles=[.05, .25, .5, .75, .95]).to_dict()}


def overlap(held_pairs, held, training, pub_held, pub_train, held_opening, train_opening):
    text_overlap = {field: set(held[field]) & set(training[field]) for field in ("op_text", "reply_text")}
    contaminated_replies = set(held.loc[held["reply_text"].isin(text_overlap["reply_text"]), "reply_id"])
    contaminated_posts = set(held.loc[held["op_text"].isin(text_overlap["op_text"]), "discussion_id"])
    marked = (held_pairs["post_id"].isin(contaminated_posts) | held_pairs["a_comment_id"].isin(contaminated_replies)
              | held_pairs["b_comment_id"].isin(contaminated_replies))
    overlaps = {
        "published_pair_ids": len(set(pub_train.pair_id) & set(pub_held.pair_id)),
        "published_discussion_ids": len(set(pub_train.post_id) & set(pub_held.post_id)),
        "published_reply_ids": len(set(train_opening.comment_id.dropna()) & set(held_opening.comment_id.dropna())),
        "extraction_discussion_ids": len(set(training.discussion_id) & set(held.discussion_id)),
        "extraction_reply_ids": len(set(training.reply_id) & set(held.reply_id)),
        "exact_op_texts": len(text_overlap["op_text"]), "exact_reply_texts": len(text_overlap["reply_text"]),
        "exact_op_reply_inputs": len(set(zip(held.op_text, held.reply_text)) & set(zip(training.op_text, training.reply_text))),
        "heldout_pairs_with_any_exact_text_overlap": int(marked.sum()),
    }
    if any(value for key, value in overlaps.items() if key.endswith("_ids")):
        raise ValueError(f"Official train/held-out identity leakage: {overlaps}")
    return overlaps, marked


def prepare_data(output, training):
    comparison = paired.import_script("published_pairs", paired.PAIR_SCRIPT)
    builder = paired.import_script("branch_builder", comparison.BUILDER)
    meta, text = builder.manifest(builder.METADATA), builder.manifest(builder.TEXT)
    if meta["raw_archive"]["sha256"] != text["raw_archive"]["sha256"]:
        raise ValueError("Metadata and texts have different official archive fingerprints.")
    files = {}
    pub_train, train_opening, _ = pair_openings(builder, meta, "train", files)
    pub_held, held_opening, duplicates = pair_openings(builder, meta, PHASE, files)
    _, raw = raw_inputs(builder, meta, text, PHASE, pub_held, set(held_opening.comment_id.dropna()), files)
    pairs, delays, exclusions = side_rows(pub_held, held_opening, raw, builder, meta, files)
    ids = set(pairs.a_comment_id) | set(pairs.b_comment_id)
    extraction = deduplicate_replies(raw.loc[raw.reply_id.isin(ids), REPLY_COLUMNS])
    original_path = training / "prepared/extraction_inputs.parquet"
    original = pd.read_parquet(original_path)
    original_pairs = original[["discussion_id"]].rename(columns={"discussion_id": "post_id"}).drop_duplicates()
    _, reconstructed = raw_inputs(builder, meta, text, "train", original_pairs, set(original.reply_id), files)
    pd.testing.assert_frame_equal(original.reset_index(drop=True), deduplicate_replies(reconstructed), check_dtype=False)
    overlaps, flagged = overlap(pairs, extraction, original, pub_held, pub_train, held_opening, train_opening)
    pairs["cross_split_exact_text_overlap"] = flagged
    if len(pairs) + sum(exclusions.values()) != len(pub_held):
        raise ValueError("Published pair counts fail to reconcile.")

    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    tokenizer_path = cache / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / TOKENIZER_REVISION / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    ops = extraction.drop_duplicates("discussion_id")
    opening_ids = set(held_opening.comment_id.dropna())
    published_op_text = set(raw.loc[raw.op_text.notna(), "discussion_id"])
    audit = {
        "source": "Official pair_task/heldout_pair_data.jsonlist.bz2 via the frozen cmv-metadata and cmv-text mirrors",
        "archive_sha256": text["raw_archive"]["sha256"],
        "published": {"pairs": len(pub_held), "unique_replies": len(opening_ids),
                      "unique_original_posts": pub_held.post_id.nunique(), "unique_discussions": pub_held.post_id.nunique()},
        "eligible": {"pairs": len(pairs), "unique_replies": len(extraction),
                     "unique_original_posts": len(ops), "unique_discussions": pairs.post_id.nunique()},
        "exclusions": exclusions,
        "missing": {"published_openings_without_reply_id": int(held_opening.comment_id.isna().sum()),
                    "published_reply_ids_without_raw_text_row": len(opening_ids - set(raw.reply_id)),
                    "published_discussions_without_linked_op_text": len(set(pub_held.post_id) - published_op_text),
                    "eligible_pairs_without_both_delays": int((pairs.a_comment_id.map(delays).isna()
                                                               | pairs.b_comment_id.map(delays).isna()).sum())},
        "duplicates": {**duplicates, "eligible_unordered_pair_duplicates": int(pairs.duplicated(
            ["post_id", "a_comment_id", "b_comment_id"]).sum()),
            "reply_instances_collapsed_to_unique_inputs": 2 * len(pairs) - len(extraction),
            "repeated_exact_reply_text_rows": int(extraction["reply_text"].duplicated().sum()),
            "repeated_exact_op_text_rows": int(ops["op_text"].duplicated().sum())},
        "pair_length_regimes": pairs["length_regime"].value_counts().to_dict(),
        "lengths": {"op": lengths(ops, "op_text", tokenizer), "reply": lengths(extraction, "reply_text", tokenizer),
                    "predictive_reply_words": pd.Series([builder.opening_word_count(text)
                        for text in extraction["reply_text"]]).describe(percentiles=[.05,.25,.5,.75,.95]).to_dict()},
        "tokenizer_proxy": {"name": "MiniLM uncased WordPiece (local tokenizer only)", "revision": TOKENIZER_REVISION,
                            "sha256": input_fingerprint(tokenizer_path)},
        "overlap": overlaps, "explicit_training_inputs_reconstructed_exactly": len(original),
        "source_shard_sha256": {str(path): digest for path, digest in files.items()},
    }
    prepared = output / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    extraction.to_parquet(prepared / "extraction_inputs.parquet", index=False)
    pairs.to_parquet(prepared / "pair_index_no_labels.parquet", index=False)
    controls = extraction[REPLY_KEY].assign(
        word_count=extraction["reply_text"].map(builder.opening_word_count),
        reply_delay_minutes=extraction["reply_id"].map(delays),
    )
    controls.to_parquet(prepared / "reply_controls_no_labels.parquet", index=False)
    json_file(output / "dataset_audit.json", audit)
    return audit


def prepare_manifest(output, training, audit):
    reference = training / "protocol"
    files = {name: reference / name for name in verify_snapshot(reference)}
    source_cfg, source_artifacts = load_protocol(reference)
    source_hashes = artifact_hashes(source_cfg, **source_artifacts)
    if source_cfg["experiment"]["phases"]["full"]["runs_per_model"] != RUNS:
        raise ValueError("The full-training schedule does not match the approved allocations.")
    experiment_path = "config/experiment.yaml"
    experiment = yaml.safe_load(files[experiment_path].read_text())
    experiment["phases"][PHASE] = {"dataset_split": PHASE, "sample_pairs": "all", "runs_per_model": RUNS}
    with TemporaryDirectory(dir=output) as temporary:
        new_recipe = Path(temporary) / "experiment.yaml"
        new_recipe.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
        freeze_protocol(output / "protocol", {**files, experiment_path: new_recipe})
    verify_snapshot(output / "protocol")
    configs, artifacts = load_protocol(output / "protocol")
    cfg = yaml.safe_load(yaml.safe_dump(configs))
    cfg["experiment"]["phases"].pop(PHASE)
    if cfg != source_cfg or artifacts != source_artifacts:
        raise ValueError("The held-out configuration changed the extraction protocol.")
    eligible = audit["eligible"]
    inputs_path = output / "prepared/extraction_inputs.parquet"
    json_file(inputs_path.with_name("preparation_metadata.json"), {
        "phase": PHASE, "split": PHASE, "sampled_pairs": eligible["pairs"],
        "total_available_pairs": eligible["pairs"], "unique_extraction_inputs": eligible["unique_replies"],
    })
    path = output / "task_manifest.parquet"
    manifest = build_task_manifest(inputs_path, configs, PHASE, **artifacts)
    save_task_manifest(manifest, path)
    tasks = load_task_manifest(path, configs, expected_phase=PHASE, **artifacts)
    hashes = artifact_hashes(configs, **artifacts)
    task_ids = [identity(task, hashes) for task in tasks]
    expected = {name: runs * eligible["unique_replies"] for name, runs in RUNS.items()}
    if Counter(task.model_name for task in tasks) != expected or len(task_ids) != len(set(task_ids)):
        raise ValueError("Held-out slot counts or extraction IDs are inconsistent.")
    provenance_path = output / "scheduled_extraction_ids.parquet"
    manifest.to_pandas().assign(extraction_id=task_ids).to_parquet(provenance_path, index=False)
    status = {
        "phase": PHASE, "scheduled": expected, "pilot_slots_reused": 0, "routes": ROUTES,
        "input_fields": REPLY_COLUMNS, "outcome_fields_read": False, "labels_exported": False,
        "training_protocol_hashes": source_hashes, "heldout_protocol_hashes": hashes,
        "preparation_only": True, "inputs_sha256": input_fingerprint(inputs_path),
        "manifest_sha256": input_fingerprint(path),
        "extraction_ids_sha256": input_fingerprint(provenance_path),
        "label_free_metadata_sha256": {name: input_fingerprint(output / "prepared" / name)
                                      for name in ("pair_index_no_labels.parquet", "reply_controls_no_labels.parquet")},
    }
    json_file(output / "extraction_preparation.json", status)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=FULL)
    parser.add_argument("--output", type=Path, default=HELDOUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = prepare_data(args.output, args.training)
    print(json.dumps({"published": audit["published"], "eligible": audit["eligible"], "exclusions": audit["exclusions"],
                      "overlap": audit["overlap"], "regimes": audit["pair_length_regimes"]}), flush=True)
    print(prepare_manifest(args.output, args.training, audit)["scheduled"], flush=True)
