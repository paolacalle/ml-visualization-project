"""Write a portable SQLite snapshot of the team explorer's two cohorts."""

from contextlib import closing
import json
import sqlite3


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def add_archived_annotations(connection, split, archive, phase, successful_ids):
    with closing(sqlite3.connect(f"{archive.resolve().as_uri()}?mode=ro", uri=True)) as source:
        records = source.execute("""
            SELECT extraction_id, json_extract(result_json, '$.extraction'),
                   json_extract(result_json, '$.validation_report.spans')
            FROM extractions WHERE phase = ? AND status = 'success'
        """, (phase,))

        def annotations():
            for extraction_id, extraction, spans in records:
                if extraction_id in successful_ids and extraction is not None:
                    successful_ids.remove(extraction_id)
                    yield extraction, spans, split, extraction_id

        connection.executemany("""
            UPDATE annotation_runs SET extraction_json = ?, validated_spans_json = ?
            WHERE split = ? AND extraction_id = ?
        """, annotations())
    if successful_ids:
        raise ValueError(f"The {split} archive is missing {len(successful_ids)} successful annotations.")


def write_database(path, datasets, archives):
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE models (
                model TEXT PRIMARY KEY, label TEXT NOT NULL
            );
            CREATE TABLE discussions (
                split TEXT, discussion_id TEXT, post_text TEXT NOT NULL,
                PRIMARY KEY (split, discussion_id)
            );
            CREATE TABLE replies (
                split TEXT, discussion_id TEXT, reply_id TEXT, reply_text TEXT NOT NULL,
                linguistic_features_json TEXT NOT NULL,
                PRIMARY KEY (split, discussion_id, reply_id),
                FOREIGN KEY (split, discussion_id) REFERENCES discussions
            );
            CREATE TABLE pairs (
                split TEXT, pair_id TEXT, discussion_id TEXT NOT NULL,
                reply_a_id TEXT NOT NULL, reply_b_id TEXT NOT NULL,
                actual_winner_side TEXT NOT NULL, length_regime TEXT NOT NULL,
                outer_fold INTEGER, argumentative_features_json TEXT NOT NULL,
                PRIMARY KEY (split, pair_id),
                FOREIGN KEY (split, discussion_id, reply_a_id) REFERENCES replies,
                FOREIGN KEY (split, discussion_id, reply_b_id) REFERENCES replies
            );
            CREATE TABLE predictions (
                split TEXT, pair_id TEXT, model TEXT REFERENCES models,
                probability_a_wins REAL NOT NULL, probability_actual_winner REAL NOT NULL,
                predicted_winner_side TEXT, correctness_credit REAL NOT NULL,
                log_odds_contributions_json TEXT,
                PRIMARY KEY (split, pair_id, model),
                FOREIGN KEY (split, pair_id) REFERENCES pairs
            );
            CREATE TABLE annotation_runs (
                split TEXT, extraction_id TEXT, discussion_id TEXT NOT NULL, reply_id TEXT NOT NULL,
                annotator TEXT NOT NULL, run_number INTEGER NOT NULL, status TEXT NOT NULL,
                feature_scores_json TEXT, extraction_json TEXT, validated_spans_json TEXT,
                PRIMARY KEY (split, extraction_id),
                FOREIGN KEY (split, discussion_id, reply_id) REFERENCES replies
            );
            CREATE INDEX annotation_runs_reply ON annotation_runs (split, discussion_id, reply_id);
        """)
        with connection:
            connection.executemany("INSERT INTO models VALUES (?, ?)", (
                (model["id"], model["label"]) for model in datasets["heldout"]["models"]
            ))
            for split, data in datasets.items():
                connection.executemany("INSERT INTO discussions VALUES (?, ?, ?)", (
                    (split, discussion, text) for discussion, text in data["posts"].items()
                ))
                replies = [(discussion, reply_id, reply) for discussion, group in data["replies"].items()
                           for reply_id, reply in group.items()]
                connection.executemany("INSERT INTO replies VALUES (?, ?, ?, ?, ?)", (
                    (split, discussion, reply_id, reply["text"], encode_json(reply["linguistic"]))
                    for discussion, reply_id, reply in replies
                ))
                connection.executemany("INSERT INTO pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    (split, pair["id"], pair["discussion"], pair["a"], pair["b"],
                     "A" if pair["aWins"] else "B", pair["regime"], pair.get("fold"), encode_json(pair["argument"]))
                    for pair in data["pairs"]
                ))
                connection.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                    (split, pair["id"], model, prediction["a"], prediction["win"],
                     prediction["side"].upper() if prediction["side"] else None, prediction["credit"],
                     encode_json(prediction["terms"]) if "terms" in prediction else None)
                    for pair in data["pairs"] for model, prediction in pair["predictions"].items()
                ))
                connection.executemany("""
                    INSERT INTO annotation_runs
                    (split, extraction_id, discussion_id, reply_id, annotator, run_number, status, feature_scores_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    (split, run["id"], discussion, reply_id, run["annotator"], run["number"], run["status"],
                     encode_json(run["features"]) if "features" in run else None)
                    for discussion, reply_id, reply in replies for run in reply["runs"]
                ))
                successful_ids = {run["id"] for _, _, reply in replies for run in reply["runs"]
                                  if run["status"] == "success"}
                archive, phase = archives[split]
                add_archived_annotations(connection, split, archive, phase, successful_ids)
