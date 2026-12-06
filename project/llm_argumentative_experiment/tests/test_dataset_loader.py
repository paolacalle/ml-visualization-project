import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_loader import (
    MANIFEST_COLUMNS,
    REPLY_COLUMNS,
    build_extraction_inputs,
    build_pair_manifest,
    build_reply_dataset,
    deduplicate_replies,
    load_dataset,
    prepare_dataset,
    sample_pairs,
    standardize_pairs,
    validate_pairs,
    validate_replies,
)


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self):
        self.assignments = pd.DataFrame([
            ("01", "d1", "r2", "r3", 1),
            ("02", "d1", "r1", "r2", 0),
            ("03", "d2", "r5", "r4", 0),
        ], columns=["pair_id", "post_id", "a_comment_id", "b_comment_id", "a_wins"])
        self.title = "  Original title  "
        self.body = "  First line\r\n\r\nSecond line\n"
        self.reply = "  > quoted excerpt\n\nOriginal opening\n\nEDIT: added detail  "
        self.posts = [
            {"post_id": "d1", "title": self.title, "body": self.body},
            {"post_id": "d2", "title": "Title-only post", "body": None},
        ]
        self.comments = [
            {"comment_id": "r1", "post_id": "d1", "body": "First comparison"},
            {"comment_id": "r2", "post_id": "d1", "body": self.reply},
            {"comment_id": "r3", "post_id": "d1", "body": "Second comparison"},
            {"comment_id": "r4", "post_id": "d2", "body": "Another winning reply"},
            {"comment_id": "r5", "post_id": "d2", "body": "Another comparison"},
            {"comment_id": "r6", "post_id": "d1", "body": "Subsequent conversation"},
        ]
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.text_root = self.directory / "cmv-text"
        self.write_text_shard("posts", self.posts)
        self.write_text_shard("comments", self.comments)
        self.pair_path = self.directory / "pair_assignments.parquet"
        self.assignments.to_parquet(self.pair_path, index=False)

    def write_text_shard(self, table, rows):
        path = self.text_root / table / "split=train" / "part-0000.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)

    def standardized(self):
        return standardize_pairs(self.assignments, text_root=self.text_root)

    def test_loads_parquet_csv_and_jsonl_without_altering_text_or_string_ids(self):
        pairs = self.standardized()
        for suffix in ("parquet", "csv", "jsonl"):
            with self.subTest(suffix=suffix):
                path = self.directory / f"pairs.{suffix}"
                if suffix == "parquet":
                    pairs.to_parquet(path, index=False)
                elif suffix == "csv":
                    pairs.to_csv(path, index=False)
                else:
                    pairs.to_json(path, orient="records", lines=True)
                pd.testing.assert_frame_equal(load_dataset(path), pairs)

    def test_requires_source_and_standardized_columns(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns: a_wins"):
            standardize_pairs(self.assignments.drop(columns="a_wins"), text_root=self.text_root)
        with self.assertRaisesRegex(ValueError, "Missing required columns: op_text"):
            validate_pairs(self.standardized().drop(columns="op_text"))

    def test_checks_invalid_identifiers_and_outcomes(self):
        for column, value in (("pair_id", None), ("post_id", "  "), ("b_comment_id", 1.5)):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "Invalid identifier"):
                standardize_pairs(self.assignments.assign(**{column: value}), text_root=self.text_root)
        with self.assertRaisesRegex(ValueError, "Invalid outcome"):
            standardize_pairs(self.assignments.assign(a_wins=2), text_root=self.text_root)

    def test_checks_missing_text_duplicate_pair_ids_and_same_reply(self):
        pairs = self.standardized()
        for column, value, error in (
            ("winning_reply_text", " \n ", "Invalid text"),
            ("pair_id", "01", "Duplicate pair ID"),
            ("losing_reply_id", "r2", "same reply"),
        ):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, error):
                validate_pairs(pairs.assign(**{column: value}))

    def test_checks_membership_and_missing_source_rows(self):
        bad = self.assignments.copy()
        bad.loc[0, "a_comment_id"] = "r4"
        with self.assertRaisesRegex(ValueError, "does not belong to discussion"):
            standardize_pairs(bad, text_root=self.text_root)
        bad.loc[0, "a_comment_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "Missing training text.*missing"):
            standardize_pairs(bad, text_root=self.text_root)

    def test_checks_duplicate_source_rows(self):
        self.write_text_shard("comments", [*self.comments, {**self.comments[0], "body": "Conflict"}])
        with self.assertRaisesRegex(ValueError, "Duplicate comment_id"):
            self.standardized()

    def test_sampling_is_independent_of_row_order_and_keeps_whole_pairs(self):
        pairs = pd.DataFrame({"pair_id": [f"p{i:04d}" for i in range(3451)], "value": range(3451)})
        smoke = sample_pairs(pairs, 10, seed=42)
        self.assertEqual(len(smoke), 10)
        pd.testing.assert_frame_equal(smoke, sample_pairs(pairs.iloc[::-1], 10, seed=42))
        pd.testing.assert_frame_equal(smoke, pairs.loc[smoke["value"]].reset_index(drop=True))
        pilot = sample_pairs(pairs, 100, seed=42)
        self.assertEqual(len(pilot), 100)
        self.assertFalse(set(smoke["pair_id"]).issubset(pilot["pair_id"]))
        pd.testing.assert_frame_equal(sample_pairs(pairs.iloc[::-1]), pairs)
        with self.assertRaisesRegex(ValueError, "Sample size"):
            sample_pairs(pairs, len(pairs) + 1)

    def test_repeated_reply_is_deduplicated_without_removing_pairs(self):
        pairs = self.standardized()
        validate_pairs(pairs)
        manifest = build_pair_manifest(pairs)
        replies = build_reply_dataset(pairs)
        self.assertEqual(len(replies), 6)
        unique = deduplicate_replies(replies)
        self.assertEqual(len(unique), 5)
        self.assertEqual(len(manifest), 3)
        self.assertEqual(manifest["winning_reply_id"].tolist(), ["r2", "r2", "r4"])
        self.assertEqual(manifest["losing_reply_id"].tolist(), ["r3", "r1", "r5"])

    def test_conflicting_reply_text_or_context_is_rejected_before_deduplication(self):
        replies = build_reply_dataset(self.standardized())
        for column, changed in (
            ("reply_text", "Conflicting reply text"),
            ("op_text", "Conflicting OP text"),
        ):
            bad = replies.copy()
            bad.loc[0, column] = changed
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, f"Conflicting {column}"):
                deduplicate_replies(bad)

    def test_preserves_complete_opening_and_exact_op_fields(self):
        heldout = self.text_root / "comments" / "split=heldout" / "part-0000.parquet"
        heldout.parent.mkdir(parents=True)
        heldout.write_text("This file must never be read.", encoding="utf-8")
        pairs = self.standardized()
        inputs = build_extraction_inputs(deduplicate_replies(build_reply_dataset(pairs)))
        by_id = {item.reply_id: item for item in inputs}
        self.assertEqual(by_id["r2"].op_text, self.title + "\n\n" + self.body)
        self.assertEqual(by_id["r2"].reply_text, self.reply)
        self.assertEqual(by_id["r4"].op_text, "Title-only post")
        self.assertNotIn("r6", by_id)

    def test_excludes_outcome_fields_and_keeps_order_when_outcomes_flip(self):
        replies = deduplicate_replies(build_reply_dataset(self.standardized()))
        self.assertEqual(replies.columns.tolist(), REPLY_COLUMNS)
        with self.assertRaisesRegex(ValueError, "Unexpected extraction fields: a_wins"):
            validate_replies(replies.assign(a_wins=1))
        flipped = standardize_pairs(
            self.assignments.assign(a_wins=1 - self.assignments["a_wins"]), text_root=self.text_root
        )
        pd.testing.assert_frame_equal(replies, deduplicate_replies(build_reply_dataset(flipped)))

    def test_persistence_round_trip_and_pair_reconstruction(self):
        output = self.directory / "manifests" / "full"
        options = {"text_root": self.text_root, "phase": "full", "output_dir": output}
        inputs, manifest, metadata = prepare_dataset(self.pair_path, **options)
        prepare_dataset(self.pair_path, **options)
        saved_manifest = pd.read_parquet(output / "pair_manifest.parquet")
        saved_replies = pd.read_parquet(output / "extraction_inputs.parquet")
        self.assertEqual(saved_manifest.columns.tolist(), MANIFEST_COLUMNS)
        pd.testing.assert_frame_equal(saved_manifest, manifest)
        self.assertEqual(saved_replies.to_dict("records"), [asdict(item) for item in inputs])
        self.assertEqual(json.loads((output / "preparation_metadata.json").read_text()), metadata)
        self.assertEqual(metadata["sampled_pairs"], 3)
        self.assertEqual(metadata["duplicates_removed"], 1)
        self.assertEqual(len(metadata["pair_source"]["sha256"]), 64)
        self.assertEqual(len(metadata["text_source"]["training_shard_sha256"]), 2)

        reply_keys = set(zip(saved_replies["discussion_id"], saved_replies["reply_id"]))
        manifest_keys = {
            (row.discussion_id, reply_id)
            for row in saved_manifest.itertuples(index=False)
            for reply_id in (row.winning_reply_id, row.losing_reply_id)
        }
        self.assertEqual(reply_keys, manifest_keys)


if __name__ == "__main__":
    unittest.main()
