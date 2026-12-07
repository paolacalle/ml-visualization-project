"""Package the existing held-out visualization exports into one offline HTML slide."""

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
HELDOUT = HERE.parents[1] / "llm_argumentative_experiment/data/results/heldout"
POLICY = "gemini_complete"
CATEGORIES = {
    "baseline_incorrect_augmented_correct": "corrected",
    "baseline_correct_augmented_correct": "both-correct",
    "baseline_incorrect_augmented_incorrect": "both-incorrect",
    "baseline_correct_augmented_incorrect": "introduced",
}
COUNTS = {"corrected": 40, "both-correct": 443, "both-incorrect": 194, "introduced": 28}
TOLERANCE = 1e-10


def rows(directory, table, columns=None, filters=None):
    return pq.read_table(directory / f"{table}.parquet", columns=columns, filters=filters).to_pylist()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def logit(p):
    return math.log(p) - math.log1p(-p)


def load_predictions(visual):
    comparison = rows(visual, "prediction_disagreement", filters=[
        ("policy", "=", POLICY), ("model", "=", "H10"), ("reference", "=", "H2"),
    ])
    contributions = defaultdict(dict)
    for row in rows(visual, "feature_log_odds_contributions", [
        "pair_id", "model", "feature", "log_odds_contribution_actual_winner", "applied_model",
    ], [("policy", "=", POLICY), ("model", "in", ["H2", "H10"])]):
        values = contributions[row["pair_id"], row["model"]]
        if row["model"] != row["applied_model"] or row["feature"] in values:
            raise ValueError(f"Unexpected contribution row: {row}")
        values[row["feature"]] = row["log_odds_contribution_actual_winner"]

    arguments = defaultdict(dict)
    for row in rows(visual, "pair_argumentative_features", filters=[("representation", "=", "gemini")]):
        arguments[row["pair_id"]][row["feature"]] = {
            side: {"value": row[f"{side}_value"], "count": row[f"{side}_valid_runs"],
                   "runs": row[f"{side}_evidence_extraction_ids"] or []}
            for side in ("a", "b")
        }

    pairs = []
    max_residual = 0
    for row in comparison:
        pair_id = row["pair_id"]
        h2, h10 = contributions[pair_id, "H2"], contributions[pair_id, "H10"]
        if not h2 or not h2.keys() < h10.keys() or not h10.keys() - h2.keys() <= arguments[pair_id].keys():
            raise ValueError(f"Unexpected H2 and H10 model terms for {pair_id}.")
        p2, p10 = (row[f"probability_actual_winner_{model}"] for model in ("baseline", "augmented"))
        terms = {feature: [h2.get(feature), value] for feature, value in h10.items()}
        total_change = math.fsum(value - (baseline if baseline is not None else 0)
                                 for baseline, value in terms.values())
        residual = max(abs(logit(p2) - math.fsum(h2.values())), abs(logit(p10) - math.fsum(h10.values())),
                       abs(logit(p10) - logit(p2) - total_change))
        if not math.isfinite(residual) or residual > TOLERANCE:
            raise ValueError(f"Frozen contributions do not reconstruct predictions for {pair_id}.")
        max_residual = max(max_residual, residual)
        pairs.append({
            "id": pair_id, "discussion": row["discussion_id"], "a": row["a_comment_id"],
            "b": row["b_comment_id"], "aWins": bool(row["a_wins"]), "regime": row["length_regime"],
            "p2": p2, "p10": p10, "category": CATEGORIES[row["correctness_category"]],
            "p2A": row["probability_a_wins_baseline"], "p10A": row["probability_a_wins_augmented"],
            "terms": terms, "argument": arguments[pair_id],
        })
    if len({pair["id"] for pair in pairs}) != len(pairs) or Counter(p["category"] for p in pairs) != COUNTS:
        raise ValueError("Held-out transition counts differ from the Gemini-complete cohort.")
    return pairs, max_residual


def load_sources(heldout, pairs):
    keys = {(pair["discussion"], pair[side]) for pair in pairs for side in ("a", "b")}
    discussions, replies = {}, defaultdict(dict)
    for row in rows(heldout / "prepared", "extraction_inputs"):
        discussion, reply = row["discussion_id"], row["reply_id"]
        if (discussion, reply) not in keys:
            continue
        post = discussions.setdefault(discussion, row["op_text"])
        if post != row["op_text"]:
            raise ValueError(f"Inconsistent OP text for {discussion}.")
        replies[discussion][reply] = {"text": row["reply_text"], "runs": []}
    for row in rows(heldout / "prepared", "reply_p6_no_labels"):
        discussion, reply = row.pop("discussion_id"), row.pop("reply_id")
        if (discussion, reply) in keys:
            replies[discussion][reply]["linguistic"] = row
    return discussions, replies, keys


def utf16_offsets(text):
    """Translate archived Python character offsets to JavaScript string offsets."""
    offsets = [0]
    for character in text:
        offsets.append(offsets[-1] + (2 if ord(character) > 0xFFFF else 1))
    return offsets


def checked_span(spans, path, quote, source, texts, offsets):
    entry = spans[path]
    if entry["extracted_text"] != quote:
        raise ValueError(f"Archived quote disagrees with its validation report at {path}.")
    if entry["status"] not in {"exact", "recovered"}:
        return None
    start, end = entry["start"], entry["end"]
    text = texts[source]
    if not (0 <= start < end <= len(text) and text[start:end] == entry["text"]):
        raise ValueError(f"Archived offset does not match the prepared source at {path}.")
    return [offsets[source][start], offsets[source][end]]


def load_annotations(heldout, visual, discussions, replies, keys):
    checkpoints, schedule = {}, defaultdict(set)
    for row in rows(visual, "annotation_checkpoints"):
        if row["phase"] != "heldout":
            continue
        schedule[row["model_name"]].add(row["run_number"])
        if (row["discussion_id"], row["reply_id"]) in keys:
            checkpoints[row["extraction_id"]] = row
    successful = {key for key, row in checkpoints.items() if row["status"] == "success"}
    nodes, edges, evidence = (defaultdict(list) for _ in range(3))
    for table, destination in [
        ("graph_nodes", nodes), ("graph_edges", edges), ("feature_run_evidence", evidence),
    ]:
        for row in rows(visual, table):
            key = row.pop("extraction_id")
            if key in successful:
                destination[key].append(row)

    def record(key, run):
        checkpoint = checkpoints[key]
        replies[checkpoint["discussion_id"]][checkpoint["reply_id"]]["runs"].append({
            "id": key, "annotator": checkpoint["model_name"], "number": checkpoint["run_number"],
            "status": checkpoint["status"], **run,
        })

    # The Parquet evidence export carries quotes and graph IDs. The archived validation
    # reports supply their original offsets and ambiguity decisions.
    database = (heldout / "results.sqlite3").resolve()
    resolved = set()
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as connection:
        for key, raw_nodes, raw_spans in connection.execute("""
            SELECT extraction_id, json_extract(result_json, '$.extraction.nodes'),
                   json_extract(result_json, '$.validation_report.spans')
            FROM extractions WHERE phase = 'heldout' AND status = 'success'
        """):
            if key not in successful:
                continue
            resolved.add(key)
            checkpoint = checkpoints[key]
            discussion, reply = checkpoint["discussion_id"], checkpoint["reply_id"]
            texts = {"op": discussions[discussion], "reply": replies[discussion][reply]["text"]}
            offsets = {source: utf16_offsets(text) for source, text in texts.items()}
            spans = json.loads(raw_spans)
            indices = {node["local_id"]: i for i, node in enumerate(json.loads(raw_nodes))}
            graph_nodes = {}
            for node in nodes[key]:
                node_id, source = node["node_id"], node["source"]
                span = checked_span(spans, f"nodes[{indices[node_id]}].text", node["text"],
                                    source, texts, offsets)
                graph_nodes[node_id] = {"source": source, "roles": node["roles"], "span": span}
                if span is None:
                    graph_nodes[node_id]["quote"] = node["text"]
            features = {}
            for row in evidence[key]:
                feature = row["feature"]
                text_spans = []
                for i, quote in enumerate(json.loads(row["text_evidence_json"])):
                    source = quote["source"]
                    span = checked_span(spans, f"features.{feature}.evidence[{i}].text",
                                        quote["text"], source, texts, offsets)
                    text_spans.append({"source": source, "span": span})
                features[feature] = {
                    "value": row["value"], "status": row["feature_status"], "nodes": row["graph_node_ids"],
                    "text": text_spans,
                }
            record(key, {"nodes": graph_nodes, "edges": [
                [edge["source_node_id"], edge["target_node_id"], edge["edge_type"], edge["inferred"]]
                for edge in edges[key]
            ], "features": features})
    if resolved != successful:
        raise ValueError("Successful checkpoints are missing archived validation reports.")
    for key in sorted(checkpoints.keys() - successful):
        record(key, {})
    return {annotator: sorted(numbers) for annotator, numbers in schedule.items()}


def validate_feature_provenance(pairs, replies):
    """Check the exported observation IDs and encode them as reply-specific run numbers."""
    for pair in pairs:
        for side in ("a", "b"):
            reply = replies[pair["discussion"]][pair[side]]
            by_id = {run["id"]: run for run in reply["runs"]}
            for feature, sides in pair["argument"].items():
                aggregate = sides[side]
                base = feature.removesuffix("_per_100_words")
                runs = [by_id[key] for key in aggregate["runs"]]
                scores = [run.get("features", {}).get(base, {}) for run in runs]
                if (len(runs) != aggregate["count"] or len({run["id"] for run in runs}) != len(runs)
                        or any(run["annotator"] != "gemini" or run["status"] != "success" for run in runs)
                        or any(score.get("status") != "valid" or score.get("value") is None for score in scores)):
                    raise ValueError(f"Invalid feature provenance for {pair['id']} / {side} / {feature}.")
                mean = math.fsum(score["value"] for score in scores) / len(scores) if scores else None
                if mean is not None and feature != base:
                    mean = mean / reply["linguistic"]["word_count"] * 100
                exported = aggregate["value"]
                matches = exported is None if mean is None else (
                    exported is not None and math.isclose(exported, mean, rel_tol=0, abs_tol=TOLERANCE)
                )
                if not matches:
                    raise ValueError(f"Feature observations do not reproduce {pair['id']} / {side} / {feature}.")
                aggregate["runs"] = sorted(run["number"] for run in runs)


def demo_pair(pairs, replies):
    """Choose a corrected case with positive, source-linked evidence in the opening run view."""
    candidates = []
    for pair in pairs:
        if pair["category"] != "corrected":
            continue
        sides = [replies[pair["discussion"]][pair[side]] for side in ("a", "b")]
        runs = [next((run for run in reply["runs"] if run["annotator"] == "gemini"
                      and run["number"] == 1 and run["status"] == "success"), None) for reply in sides]
        if any(run is None or not any(node["source"] == "reply" and node["span"]
                                      for node in run["nodes"].values()) for run in runs):
            continue
        for feature, (baseline, contribution) in pair["terms"].items():
            if baseline is not None or contribution <= 0:
                continue
            for run in runs:
                evidence = run["features"].get(feature, {})
                if any(item["span"] is not None for item in evidence.get("text", [])) or any(
                    run["nodes"][node_id]["span"] is not None for node_id in evidence.get("nodes", [])
                ):
                    candidates.append((contribution, pair["id"], feature))
    if not candidates:
        return {"pair": next(pair["id"] for pair in pairs if pair["category"] == "corrected"), "feature": ""}
    _, pair_id, feature = max(candidates)
    return {"pair": pair_id, "feature": feature}


def build(heldout, output):
    visual = heldout / "evaluation/visualization"
    manifest = json.loads((visual / "manifest.json").read_text())
    for name in ("prediction_disagreement", "feature_log_odds_contributions", "pair_argumentative_features",
                 "annotation_checkpoints", "graph_nodes", "graph_edges", "feature_run_evidence"):
        filename = f"{name}.parquet"
        if digest(visual / filename) != manifest["sha256"][filename]:
            raise ValueError(f"Export fingerprint differs from the visualization manifest for {filename}.")
    preparation = json.loads((heldout / "extraction_preparation.json").read_text())
    integrity = json.loads((heldout / "evaluation/integrity_before_unblinding.json").read_text())
    for filename, expected in {
        "extraction_inputs.parquet": preparation["inputs_sha256"],
        "reply_p6_no_labels.parquet": integrity["p6_sha256"],
    }.items():
        if digest(heldout / "prepared" / filename) != expected:
            raise ValueError(f"The prepared input fingerprint differs for {filename}.")
    pairs, residual = load_predictions(visual)
    discussions, replies, keys = load_sources(heldout, pairs)
    schedule = load_annotations(heldout, visual, discussions, replies, keys)
    validate_feature_provenance(pairs, replies)
    data = {"pairs": pairs, "posts": discussions, "replies": replies, "featureGroups": manifest["features"],
            "annotationSchedule": schedule, "tolerance": TOLERANCE, "demo": demo_pair(pairs, replies)}
    packed = base64.b64encode(gzip.compress(json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode(), mtime=0)).decode()
    replacements = {
        "DATA": packed, "D3": (HERE / "vendor/d3.min.js").read_text(),
        "D3_LICENSE": "<!-- D3 redistribution notice\n" + (HERE / "vendor/D3-LICENSE").read_text() + "-->",
        "CSS": (HERE / "slide.css").read_text(), "APP": (HERE / "explorer.js").read_text(),
    }
    html = re.sub(r"<!-- (DATA|D3|D3_LICENSE|CSS|APP) -->", lambda m: replacements[m[1]],
                  (HERE / "slide.html").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as target:
        target.write(html)
    Path(target.name).replace(output)
    print(f"Built {output} with {len(pairs)} pairs and {len(discussions)} discussions.")
    print(f"Maximum log-odds reconstruction residual: {residual:.3g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, default=HELDOUT)
    parser.add_argument("--output", type=Path, default=HERE / "index.html")
    options = parser.parse_args()
    build(options.heldout, options.output)
