"""Read archived annotation, label, timing, and prediction records."""

from collections import Counter
from contextlib import closing, contextmanager
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import yaml


PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENT = PROJECT / "llm_argumentative_experiment"
ARCHIVE = EXPERIMENT / "data/results"
PROCESSED = PROJECT / "data/processed"
COHORTS = {"full_training": "analysis", "heldout": "annotations", "pilot": "analysis"}
REPLY_KEY = ["discussion_id", "reply_id"]
RUN_KEY = ["model_name", "run_number"]
TASK_KEY = ["phase", *RUN_KEY, *REPLY_KEY]
TRAIN_PAIRS = PROCESSED / "linguistic-features/training_pair_assignments.parquet"


def relative(path):
    return path.relative_to(PROJECT.parent).as_posix()


@contextmanager
def connect(path):
    wal = path.with_name(f"{path.name}-wal")
    if not wal.exists() or not wal.stat().st_size:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            yield db
        return

    # Load committed WAL rows in a temporary copy. SQLite can build its WAL
    # index there without opening the archive's shared-memory file.
    with TemporaryDirectory(prefix="argumentative-sqlite-") as folder:
        snapshot = Path(folder) / path.name
        before = [(item.stat().st_size, item.stat().st_mtime_ns) for item in (path, wal)]
        if sys.platform == "darwin":
            subprocess.run(["cp", "-c", str(path), str(snapshot)], check=True)
        else:
            shutil.copyfile(path, snapshot)
        shutil.copyfile(wal, snapshot.with_name(wal.name))
        after = [(item.stat().st_size, item.stat().st_mtime_ns) for item in (path, wal)]
        if before != after:
            raise ValueError(f"The annotation archive changed while copying {path}.")
        with closing(sqlite3.connect(f"{snapshot.as_uri()}?mode=ro", uri=True)) as db:
            yield db


def pair_metadata(cohort):
    run = ARCHIVE / cohort
    if cohort == "heldout":
        pairs = pd.read_parquet(run / "prepared/pair_index_no_labels.parquet")
        outcomes = pd.read_parquet(run / "evaluation/actual_outcomes.parquet")
        pairs = pairs.merge(outcomes, on=["pair_id", "post_id"], validate="one_to_one")
        timing = pd.read_parquet(run / "prepared/reply_controls_no_labels.parquet")
    else:
        pairs = pd.read_parquet(TRAIN_PAIRS)
        timing_paths = sorted(
            (PROCESSED / "linguistic-features/reply-timing").glob("*/opening_scores.parquet")
        )
        if len(timing_paths) != 1:
            raise ValueError("Expected one archived training opening-timing export.")
        timing = pd.read_parquet(timing_paths[0]).reset_index().rename(
            columns={"post_id": "discussion_id", "comment_id": "reply_id"}
        )
    if not pairs["a_wins"].isin([0, 1]).all():
        raise ValueError(f"Unexpected pair outcomes in {cohort}.")
    winners = pairs["a_comment_id"].where(pairs["a_wins"].eq(1), pairs["b_comment_id"])
    losers = pairs["b_comment_id"].where(pairs["a_wins"].eq(1), pairs["a_comment_id"])
    if cohort != "heldout":
        expected = pd.read_parquet(run / "prepared/pair_manifest.parquet")
        observed = pairs.assign(
            discussion_id=pairs["post_id"], winning_reply_id=winners, losing_reply_id=losers,
        ).set_index("pair_id")
        matched = observed.loc[expected["pair_id"], expected.columns.drop("pair_id")]
        pd.testing.assert_frame_equal(
            matched.reset_index(drop=True), expected.drop(columns="pair_id"), check_dtype=False
        )
        pairs = pairs.loc[pairs["pair_id"].isin(expected["pair_id"])]

    links = pd.concat([
        pairs[["pair_id", "post_id", f"{side}_comment_id", f"{side}_word_count", "a_wins"]]
        .rename(columns={
            "post_id": "discussion_id", f"{side}_comment_id": "reply_id",
            f"{side}_word_count": "reply_word_count",
        })
        .assign(side=side, delta_winning_branch=lambda rows: rows["a_wins"].eq(outcome))
        .drop(columns="a_wins")
        for side, outcome in (("a", 1), ("b", 0))
    ], ignore_index=True)
    fields = ["reply_word_count", "delta_winning_branch"]
    if links.groupby(REPLY_KEY)[fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError(f"Inconsistent reply outcomes or word counts in {cohort}.")
    inputs_path = run / "prepared/extraction_inputs.parquet"
    inputs = pd.read_parquet(inputs_path, columns=REPLY_KEY)
    replies = links[[*REPLY_KEY, *fields]].drop_duplicates()
    replies = inputs.merge(replies, on=REPLY_KEY, how="outer", validate="one_to_one", indicator=True)
    if not replies["_merge"].eq("both").all() or not replies["reply_word_count"].gt(0).all():
        raise ValueError(f"Archived inputs and pair metadata differ in {cohort}.")
    replies = replies.drop(columns="_merge").merge(
        timing[[*REPLY_KEY, "reply_delay_minutes"]], on=REPLY_KEY, how="left", validate="one_to_one",
    )
    replies["reply_delay_minutes"] = replies["reply_delay_minutes"].where(
        replies["reply_delay_minutes"].ge(0)
    )
    replies["text_source"] = relative(inputs_path)
    predictions_path = (
        run / "scoring/predictions_no_labels.parquet" if cohort == "heldout"
        else ARCHIVE / "heldout/models/training_oof_predictions.parquet"
    )
    probability = "probability_a_wins" if cohort == "heldout" else "oof_probability_a_wins"
    predictions = pd.read_parquet(
        predictions_path, columns=["pair_id", "post_id", "a_comment_id", "b_comment_id", probability]
    )
    available = predictions.loc[predictions[probability].notna(), [
        "pair_id", "post_id", "a_comment_id", "b_comment_id",
    ]].drop_duplicates()
    if available["pair_id"].duplicated().any():
        raise ValueError(f"Conflicting prediction identifiers in {cohort}.")
    pair_ids = ["pair_id", "post_id", "a_comment_id", "b_comment_id"]
    expected = pairs[pair_ids].set_index("pair_id")
    actual = available.loc[available["pair_id"].isin(expected.index)].set_index("pair_id")
    pd.testing.assert_frame_equal(actual, expected.loc[actual.index], check_dtype=False)
    links["prediction_source"] = (
        pd.Series(relative(predictions_path), index=links.index)
        .where(links["pair_id"].isin(available["pair_id"]))
    )
    return replies, links


def taxonomy(run):
    config = run / "protocol/config"
    return tuple(yaml.safe_load((config / f"{part}.yaml").read_text())[part]
                 for part in ("components", "relationships"))


def read_annotations(cohort, count_graph):
    run = ARCHIVE / cohort
    source = run / "results.sqlite3"
    manifest = pd.read_parquet(run / "task_manifest.parquet")
    archived = pd.read_parquet(run / COHORTS[cohort] / "run_features.parquet", columns=[
        *RUN_KEY, *REPLY_KEY, "extraction_id", "status",
    ])
    fields = [
        *TASK_KEY, "extraction_id", "status", "attempt_count", "input_hash", "config_hash", "prompt_hash",
    ]
    records, features, issues = [], [], Counter()
    # Parse the stored result once in SQLite and return only graph and audit fields.
    query = f"""
        SELECT {", ".join(fields)},
               json_extract(result_json, '$.user_prompt_hash', '$.response.requested_model',
                   '$.response.returned_model', '$.reused_from.extraction_id',
                   '$.validation_report.is_valid', '$.validation_report.errors',
                   '$.validation_report.warnings', '$.error.category',
                   '$.extraction.nodes', '$.extraction.edges')
        FROM extractions
    """
    with connect(source) as db:
        for *values, payload in db.execute(query):
            record = dict(zip(fields, values))
            (user_prompt, requested, returned, reused, is_valid, errors, warnings, api_category,
             nodes, edges) = json.loads(payload)
            record.update(user_prompt_hash=user_prompt, requested_model=requested,
                          returned_model=returned, reused_extraction_id=reused,
                          validation_error_count=len(errors or []), validation_warning_count=len(warnings or []),
                          annotation_database=relative(source))
            status = record["status"]
            run_key = tuple(record[key] for key in RUN_KEY)
            for level, messages in (("error", errors), ("warning", warnings)):
                for code in {message["code"] for message in messages or []}:
                    issues[(*run_key, level, code)] += 1
            if api_category:
                issues[(*run_key, "api", api_category)] += 1
            counts = {}
            complete = status == "success" and is_valid is True
            if complete and isinstance(nodes, list) and isinstance(edges, list):
                counts = count_graph(nodes, edges)
            record["annotation_complete"] = bool(counts)
            records.append(record)
            if counts:
                features.append({"extraction_id": record["extraction_id"], **counts})

    results = pd.DataFrame(records)
    export_key = [*RUN_KEY, *REPLY_KEY, "extraction_id", "status"]
    pd.testing.assert_frame_equal(
        results[export_key].sort_values(export_key).reset_index(drop=True),
        archived[export_key].dropna(subset="extraction_id").sort_values(export_key).reset_index(drop=True),
        check_dtype=False,
    )
    data = manifest.merge(
        results, on=[*TASK_KEY, "user_prompt_hash"], how="outer", validate="one_to_one", indicator=True,
    )
    if data["_merge"].eq("right_only").any():
        raise ValueError(f"Unexpected annotation or user prompt hash in {cohort}.")
    data = data.drop(columns="_merge")
    data["status"] = data["status"].fillna("missing")
    data["annotation_complete"] = data["annotation_complete"].eq(True)
    data = data.merge(pd.DataFrame(features), on="extraction_id", how="left", validate="many_to_one")
    return data, pd.DataFrame(
        [(*key, count) for key, count in sorted(issues.items())],
        columns=[*RUN_KEY, "severity", "code", "affected_results"],
    )


def diagnostic_inventory(training_replies):
    """Inventory stored diagnostic runs without treating them as outcome samples."""
    records, overlap = [], []
    labels = training_replies[REPLY_KEY + ["delta_winning_branch"]]
    for source in sorted(ARCHIVE.rglob("*.sqlite3")):
        if source.name not in {"results.sqlite3", "extractions.sqlite3"} or source.parent.name in COHORTS:
            continue
        with connect(source) as db:
            observed = pd.read_sql_query(
                f"SELECT {', '.join(TASK_KEY)}, status FROM extractions", db
            )
        manifest_path = source.parent / "task_manifest.parquet"
        if not manifest_path.exists():
            manifest_path = source.parent / "prepared/task_manifest.parquet"
        if manifest_path.exists():
            manifest = pd.read_parquet(manifest_path, columns=TASK_KEY)
            frame = manifest.merge(observed, on=TASK_KEY, how="outer", validate="one_to_one")
        else:
            frame = observed
        frame["status"] = frame["status"].fillna("missing")
        frame = frame.merge(labels, on=REPLY_KEY, how="left", validate="many_to_one")
        for key, sample in frame.groupby(["phase", *RUN_KEY]):
            for (outcome, status), rows in sample.groupby(
                ["delta_winning_branch", "status"], dropna=False, sort=False
            ):
                records.append((relative(source), *key, outcome, status, len(rows)))
        valid = frame.loc[frame["status"].eq("success")]
        for phase, rows in valid.groupby("phase"):
            reply_sets = {model: set(block[REPLY_KEY].itertuples(index=False, name=None))
                          for model, block in rows.groupby("model_name")}
            for left in sorted(reply_sets):
                for right in sorted(name for name in reply_sets if name > left):
                    overlap.append((relative(source), phase, left, right,
                                    len(reply_sets[left] & reply_sets[right])))
    return (
        pd.DataFrame(records, columns=[
            "annotation_database", "phase", *RUN_KEY, "delta_winning_branch", "status", "replies",
        ]),
        pd.DataFrame(overlap, columns=[
            "annotation_database", "phase", "model_left", "model_right", "shared_successful_replies",
        ]),
    )
