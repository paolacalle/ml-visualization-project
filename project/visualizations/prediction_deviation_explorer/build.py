"""Build the offline model comparison explorer and optional team results bundle."""

import argparse
import base64
from collections import defaultdict
from contextlib import closing
import csv
import gzip
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq

from team_results import encode_json, write_database


HERE = Path(__file__).resolve().parent
HELDOUT = HERE.parents[1] / "llm_argumentative_experiment/data/results/heldout"
POLICY = "gemini_complete"
MODELS = {
    "H0": "Word count",
    "H1": "Length and timing",
    "H2": "Linguistic P6",
    "H3": "Argumentative only",
    "H9": "Controls and argumentative features",
    "H10": "Linguistic and argumentative features",
    "H11": "Linguistic and selected argumentative quality features",
    "Latent": "Latent representation",
}
TEAM_MODELS = {
    "H2": "Text measures",
    "H3": "Argument structure",
    "H10": "Combined",
}
TEAM_PRESETS = [
    ("H2", "H3", "Text measures vs. Argument structure"),
    ("H2", "H10", "Text measures vs. Combined"),
    ("H3", "H10", "Argument structure vs. Combined"),
]
TEAM_OUTPUT = HERE / "dist/team-model-comparison.html"
TEAM_TITLE = "Modelling Arguments: Comparing Approaches"
TEAM_CREDITS = "Paola Calle, Evan Powell, George Buck and David Lopez · Group 18"
TOLERANCE = 1e-10


def rows(directory, table, columns=None, filters=None):
    return pq.read_table(directory / f"{table}.parquet", columns=columns, filters=filters).to_pylist()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def logit(p):
    return math.log(p) - math.log1p(-p)


def load_predictions(visual, models=MODELS):
    cohort = {}
    for row in rows(visual, "pairs", filters=[(POLICY, "=", True)]):
        if row["pair_id"] in cohort:
            raise ValueError(f"Duplicate held-out pair {row['pair_id']}.")
        cohort[row["pair_id"]] = row

    predictions = defaultdict(dict)
    seen = set()
    model_filter = [("policy", "=", POLICY), ("model", "in", list(models))]
    for row in rows(visual, "predictions", filters=model_filter):
        pair_id, model = row["pair_id"], row["model"]
        pair = cohort[pair_id]
        keys = ("post_id", "discussion_id", "a_comment_id", "b_comment_id", "a_wins", "actual_winner_reply_id")
        if any(pair[key] != row[key] for key in keys) or (pair_id, model) in seen:
            raise ValueError(f"Prediction keys or orientation disagree for {model} / {pair_id}.")
        seen.add((pair_id, model))
        probability = row["probability_a_wins"]
        if probability is None or not math.isfinite(probability) or not 0 <= probability <= 1:
            continue
        actual_winner = pair["a_comment_id"] if pair["a_wins"] else pair["b_comment_id"]
        predicted = "a" if probability > 0.5 else "b" if probability < 0.5 else None
        predicted_id = pair[f"{predicted}_comment_id"] if predicted else None
        credit = float(predicted_id == actual_winner) if predicted else 0.5
        winner_probability = probability if pair["a_wins"] else 1 - probability
        if (actual_winner != row["actual_winner_reply_id"] or predicted_id != row["predicted_winner_reply_id"]
                or (predicted is None) != row["prediction_tie"] or credit != row["correctness_credit"]
                or not math.isclose(winner_probability, row["probability_actual_winner"], rel_tol=0, abs_tol=TOLERANCE)):
            raise ValueError(f"Frozen outcome, prediction, or tie credit disagrees for {model} / {pair_id}.")
        predictions[pair_id][model] = {
            "a": probability, "win": row["probability_actual_winner"], "side": predicted, "credit": credit,
        }

    contributions = defaultdict(dict)
    for row in rows(visual, "feature_log_odds_contributions", [
        "pair_id", "model", "feature", "log_odds_contribution_actual_winner", "applied_model", "baseline_fallback",
    ], model_filter):
        key = row["pair_id"], row["model"]
        if row["baseline_fallback"] or row["model"] != row["applied_model"]:
            continue
        values = contributions[key]
        if row["feature"] in values:
            raise ValueError(f"Duplicate contribution term: {key} / {row['feature']}.")
        values[row["feature"]] = row["log_odds_contribution_actual_winner"]

    max_residual = incompatible = 0
    for (pair_id, model), terms in contributions.items():
        model_prediction = predictions.get(pair_id, {}).get(model)
        if model_prediction is None:
            continue
        probability = model_prediction["win"]
        residual = abs(logit(probability) - math.fsum(terms.values())) if 0 < probability < 1 else math.inf
        if not math.isfinite(residual) or residual > TOLERANCE:
            incompatible += 1
            continue
        max_residual = max(max_residual, residual)
        model_prediction["terms"] = terms

    arguments = defaultdict(dict)
    for row in rows(visual, "pair_argumentative_features", filters=[("representation", "=", "gemini")]):
        if row["pair_id"] in cohort:
            arguments[row["pair_id"]][row["feature"]] = {
                side: {"value": row[f"{side}_value"], "count": row[f"{side}_valid_runs"],
                       "runs": row[f"{side}_evidence_extraction_ids"] or []}
                for side in ("a", "b")
            }

    pairs = [{
        "id": pair_id, "discussion": row["discussion_id"], "a": row["a_comment_id"],
        "b": row["b_comment_id"], "aWins": bool(row["a_wins"]), "regime": row["length_regime"],
        "predictions": predictions[pair_id], "argument": arguments[pair_id],
    } for pair_id, row in cohort.items()]
    registry = [{"id": model, "label": label, "coverage": sum(model in pair["predictions"] for pair in pairs)}
                for model, label in models.items()]
    return pairs, registry, max_residual, incompatible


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
        baseline = pair["predictions"].get("H2", {})
        combined = pair["predictions"].get("H10", {})
        if baseline.get("credit") != 0 or combined.get("credit") != 1:
            continue
        sides = [replies[pair["discussion"]][pair[side]] for side in ("a", "b")]
        runs = [next((run for run in reply["runs"] if run["annotator"] == "gemini"
                      and run["number"] == 1 and run["status"] == "success"), None) for reply in sides]
        if any(run is None or not any(node["source"] == "reply" and node["span"]
                                      for node in run["nodes"].values()) for run in runs):
            continue
        for feature, contribution in combined.get("terms", {}).items():
            if feature in baseline.get("terms", {}) or contribution <= 0:
                continue
            for run in runs:
                evidence = run["features"].get(feature, {})
                if any(item["span"] is not None for item in evidence.get("text", [])) or any(
                    run["nodes"][node_id]["span"] is not None for node_id in evidence.get("nodes", [])
                ):
                    candidates.append((contribution, pair["id"], feature))
    if not candidates:
        return {"pair": pairs[0]["id"] if pairs else "", "feature": ""}
    _, pair_id, feature = max(candidates)
    return {"pair": pair_id, "feature": feature}


def load_team_training(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        data = json.load(source)
    if data["dataset"] != "train" or data["policy"] != POLICY or not data["pairs"]:
        raise ValueError("Expected the Gemini-complete training prediction export.")
    for pair in data["pairs"]:
        if not TEAM_MODELS.keys() <= pair["predictions"].keys():
            raise ValueError(f"Training predictions are incomplete for {pair['id']}.")
        pair["predictions"] = {model: pair["predictions"][model] for model in TEAM_MODELS}
    data["models"] = [{"id": model, "label": label, "coverage": len(data["pairs"])}
                      for model, label in TEAM_MODELS.items()]
    data["defaultModels"] = ["H2", "H10"]
    data["comparisonPresets"] = TEAM_PRESETS
    return data


def prediction_csv(pairs, *, training=False):
    predictions = StringIO(newline="")
    writer = csv.writer(predictions)
    fields = [
        "pair_id", "discussion_id", "reply_a_id", "reply_b_id", "length_regime",
        "actual_winner_side", "model", "probability_a_wins", "probability_actual_winner",
        "predicted_winner_side", "correctness_credit",
    ]
    if training:
        fields.append("outer_fold")
    writer.writerow(fields)
    for pair in pairs:
        for model, prediction in pair["predictions"].items():
            row = [
                pair["id"], pair["discussion"], pair["a"], pair["b"], pair["regime"],
                "A" if pair["aWins"] else "B", model, prediction["a"], prediction["win"],
                (prediction["side"] or "").upper(), prediction["credit"],
            ]
            if training:
                row.append(pair["fold"])
            writer.writerow(row)
    return predictions.getvalue()


def write_team_bundle(output, html, payload, data, training, heldout):
    readme = f"""# Three-model comparison explorer

Open `team-model-comparison.html` in a browser to use the explorer offline.
Use **Dataset** to switch between the frozen held-out results and training
out-of-fold predictions. Each training prediction was scored in its outer
validation fold.

The page calls the held-out pairs **Test pairs**. The data files and the database
call them held-out (`heldout`).

- `predictions.csv` and `training-predictions.csv` contain the predictions for
  the held-out and training cohorts, respectively. A blank predicted winner
  indicates a tie and earns 0.5 correctness credit. The training CSV includes
  the outer fold.
- `explorer-data.json` is the exact held-out dataset embedded in the HTML.
- `results.db` opens in any SQLite client. Query `predictions` for model scores,
  `pairs` for outcomes and outer folds, `annotation_runs` for scores, status,
  and archived structured extractions and validated spans, and `discussions`
  and `replies` for the original text. Join predictions to pairs on `split`
  and `pair_id`. In this database, the split values are `train` and `heldout`.

The data files identify the models by ID: H2 is Text measures (linguistic P6
features, length, and timing), H3 is Argument structure (argumentative features
only), and H10 is Combined (both sets). The data covers {len(data['pairs']):,}
held-out pairs and {len(training['pairs']):,} training pairs under the Gemini-complete
policy. The bundle includes original post and reply text for both cohorts. Use
your team's private sharing channel.
"""
    bundle = output.with_name(f"{output.stem}-bundle.zip")
    with TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory)
        database = staging / "results.db"
        write_database(database, {"heldout": data, "train": training}, {
            "heldout": (heldout / "results.sqlite3", "heldout"),
            "train": (heldout.parent / "full_training/results.sqlite3", "full"),
        })
        temporary_bundle = staging / bundle.name
        with ZipFile(temporary_bundle, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("team-model-comparison.html", html)
            archive.writestr("explorer-data.json", payload)
            archive.writestr("predictions.csv", prediction_csv(data["pairs"]))
            archive.writestr("training-predictions.csv", prediction_csv(training["pairs"], training=True))
            archive.write(database, "results.db")
            archive.writestr("README.md", readme)
        temporary_bundle.replace(bundle)
    print(f"Built {bundle} with the offline explorer and its data.")


def render(packed, training_data, *, team=False):
    replacements = {
        "DATA": packed, "TRAINING": training_data, "D3": (HERE / "vendor/d3.min.js").read_text(),
        "D3_LICENSE": "<!-- D3 redistribution notice\n" + (HERE / "vendor/D3-LICENSE").read_text() + "-->",
        "CSS": (HERE / "slide.css").read_text(), "APP": (HERE / "explorer.js").read_text(),
        "INTRO": (HERE / "team_intro.html").read_text() if team else "",
    }
    page = (HERE / "slide.html").read_text()
    if team:
        page = page.replace("Multi-Model Comparison Explorer", TEAM_TITLE)
        page = page.replace('<p id="comparison-subtitle">Test pairs</p>',
                            f'<p id="comparison-subtitle" data-fixed>{TEAM_CREDITS}</p>')
    return re.sub(r"<!-- (DATA|TRAINING|D3|D3_LICENSE|CSS|APP|INTRO) -->", lambda m: replacements[m[1]], page)


def write_html(output, html):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as target:
        target.write(html)
    Path(target.name).replace(output)


def rebuild_from(source, output, *, team=False):
    """Re-render the page from the current sources, reusing the data embedded in a built HTML file."""
    html = source.read_text(encoding="utf-8")
    blobs = {}
    for name in ("heldout-data", "training-data"):
        match = re.search(rf'<script id="{name}" type="application/octet-stream">([^<]*)</script>', html)
        if match is None:
            raise ValueError(f"{source} has no embedded {name} block.")
        blobs[name] = match[1]
    write_html(output, render(blobs["heldout-data"], blobs["training-data"], team=team))
    print(f"Rebuilt {output} from the sources, reusing the data embedded in {source}.")


def build(heldout, output, ensemble_visual=None, *, team=False):
    visual = heldout / "evaluation/visualization"
    manifest = json.loads((visual / "manifest.json").read_text())
    for name in ("pairs", "predictions", "feature_log_odds_contributions", "pair_argumentative_features",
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
    pairs, registry, residual, incompatible = load_predictions(visual, TEAM_MODELS if team else MODELS)
    if team:
        missing = [model["id"] for model in registry if not model["coverage"]]
        if missing:
            raise ValueError(f"Team export is missing held-out predictions for {', '.join(missing)}.")
    discussions, replies, keys = load_sources(heldout, pairs)
    schedule = load_annotations(heldout, visual, discussions, replies, keys)
    validate_feature_provenance(pairs, replies)
    data = {"pairs": pairs, "posts": discussions, "replies": replies, "featureGroups": manifest["features"],
            "annotationSchedule": schedule, "tolerance": TOLERANCE, "demo": demo_pair(pairs, replies),
            "models": registry, "evaluationTotal": manifest["pairs"], "policy": POLICY}
    if team:
        data["comparisonPresets"] = TEAM_PRESETS
    payload = encode_json(data).encode()
    packed = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    default_training = heldout.parent / "full_training/predictive/ensembles/visualization.json.gz"
    if team:
        training = load_team_training(ensemble_visual or default_training)
        training_data = base64.b64encode(gzip.compress(encode_json(training).encode(), mtime=0)).decode()
    else:
        ensemble_visual = ensemble_visual or (default_training if default_training.is_file() else None)
        training_data = base64.b64encode(ensemble_visual.read_bytes()).decode() if ensemble_visual else ""
    html = render(packed, training_data, team=team)
    output.parent.mkdir(parents=True, exist_ok=True)
    if team:
        write_team_bundle(output, html, payload, data, training, heldout)
    write_html(output, html)
    print(f"Built {output} with {len(pairs)} pairs and {len(discussions)} discussions.")
    print(f"Maximum log-odds reconstruction residual: {residual:.3g}.")
    if incompatible:
        print(f"{incompatible} prediction rows have contribution exports that failed log-odds reconstruction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, default=HELDOUT)
    parser.add_argument("--output", type=Path, help="Override the output HTML path.")
    parser.add_argument("--ensemble-visual", type=Path, help="Explicit path to the training-only visualization.json.gz.")
    parser.add_argument("--team", action="store_true", help="Bundle the explorer and SQLite results for H2, H3, and H10.")
    parser.add_argument("--reuse-data", type=Path, metavar="HTML",
                        help="Skip the exports and reuse the data embedded in an already built HTML file.")
    options = parser.parse_args()
    output = options.output or (TEAM_OUTPUT if options.team else HERE / "index.html")
    if options.reuse_data:
        rebuild_from(options.reuse_data, output, team=options.team)
    else:
        build(options.heldout, output, options.ensemble_visual, team=options.team)
