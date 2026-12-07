"""Build joined visualization tables and read-only evidence references for the frozen evaluation."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from prepare_heldout_extraction import HELDOUT, json_file
from evaluate_heldout_independent import CONTRASTS, annotation_inputs
from evaluate_predictive_pilot import REPLY_KEY, input_fingerprint
from freeze_heldout_models import POLICIES, REFERENCES, annotation_design, designs
from report_heldout_extraction import read
from storage import ExtractionStore

COMPARISON_FIELDS = ["pair_id", "policy", "probability_a_wins", "probability_actual_winner",
                     "correctness_credit", "baseline_fallback", "prediction_tie"]
BASE_KEYS = ["policy", "pair_id", "model"]


def pairs_and_predictions(run, evaluation):
    cohort_source = evaluation / "evaluation_cohorts_no_labels.parquet"
    positions = pd.read_parquet(cohort_source).set_index("pair_id", drop=False)
    outcomes_file = evaluation / "actual_outcomes.parquet"
    manifest = read(evaluation / "evaluation_manifest.json")
    integrity_file = evaluation / "integrity_before_unblinding.json"
    integrity = read(integrity_file)
    if (manifest["outcomes_sha256"] != input_fingerprint(outcomes_file)
            or manifest["integrity_sha256"] != input_fingerprint(integrity_file)
            or integrity["cohort_sha256"] != input_fingerprint(cohort_source)):
        raise ValueError("The unblinded evaluation artifacts failed their integrity checks.")
    outcomes = pd.read_parquet(outcomes_file).set_index("pair_id").loc[positions.index]
    if not outcomes["post_id"].eq(positions["post_id"]).all():
        raise ValueError("Outcome discussion keys disagree with the frozen pair index.")
    controls = pd.read_parquet(run / "prepared/reply_controls_no_labels.parquet").set_index(REPLY_KEY)
    positions["a_wins"] = outcomes["a_wins"]
    positions["discussion_id"] = positions["post_id"]
    positions["actual_winner_reply_id"] = positions["a_comment_id"].where(positions["a_wins"].eq(1),
                                                                         positions["b_comment_id"])
    for side in ("a", "b"):
        keys = pd.MultiIndex.from_arrays([positions["post_id"], positions[f"{side}_comment_id"]], names=REPLY_KEY)
        associated = controls.loc[keys].set_axis(positions.index)
        positions[f"{side}_word_count"] = associated["word_count"]
        positions[f"{side}_reply_delay_minutes"] = associated["reply_delay_minutes"]
        positions[f"{side}_log1p_reply_delay_minutes"] = np.log1p(associated["reply_delay_minutes"])
    for feature in ("word_count", "reply_delay_minutes", "log1p_reply_delay_minutes"):
        positions[f"a_minus_b_{feature}"] = positions[f"a_{feature}"] - positions[f"b_{feature}"]

    predictions = run / "scoring/predictions_no_labels.parquet"
    if input_fingerprint(predictions) != manifest["heldout_prediction_sha256"]:
        raise ValueError("The sealed predictions changed before export.")
    scored = pd.read_parquet(predictions).merge(
        positions[["pair_id", "discussion_id", "a_wins", "actual_winner_reply_id", "deduplicated"]].reset_index(drop=True),
        on="pair_id", validate="many_to_one",
    )
    prob, y = scored["probability_a_wins"], scored["a_wins"]
    a_pred = prob.gt(0.5)
    tied = prob.eq(0.5)
    scored["prediction_tie"] = tied
    scored["predicted_winner_reply_id"] = scored["a_comment_id"].where(a_pred, scored["b_comment_id"]).mask(tied)
    scored["prediction_correct"] = a_pred.eq(y).astype("boolean").mask(tied)
    scored["correctness_credit"] = np.where(tied, 0.5, a_pred.eq(y).astype(float))
    scored["probability_actual_winner"] = prob.where(y.eq(1), 1 - prob)
    epsilon = np.finfo(float).eps
    scored["pair_log_loss"] = -np.log(scored["probability_actual_winner"].clip(epsilon, 1 - epsilon))
    scored["pair_brier"] = (prob - y) ** 2
    return positions, scored


def disagreement_rows(pairs, predictions):
    pieces = []
    fields = [*COMPARISON_FIELDS, "pair_log_loss", "pair_brier"]
    for model, reference, comparison in CONTRASTS:
        candidate = predictions.loc[predictions.model.eq(model), fields]
        baseline = predictions.loc[predictions.model.eq(reference), fields]
        block = candidate.merge(baseline, on=["pair_id", "policy"], validate="one_to_one",
                                suffixes=("_augmented", "_baseline"))
        b, a = block["correctness_credit_baseline"], block["correctness_credit_augmented"]
        block["correctness_category"] = np.select(
            [b.eq(1) & a.eq(1), b.eq(0) & a.eq(1), b.eq(1) & a.eq(0), b.eq(0) & a.eq(0)],
            ["baseline_correct_augmented_correct", "baseline_incorrect_augmented_correct",
             "baseline_correct_augmented_incorrect", "baseline_incorrect_augmented_incorrect"],
            default="tie_involved",
        )
        for value in ("probability_a_wins", "probability_actual_winner", "correctness_credit",
                      "pair_log_loss", "pair_brier"):
            block[f"delta_{value}"] = block[f"{value}_augmented"] - block[f"{value}_baseline"]
        pieces.append(block.assign(model=model, reference=reference, comparison=comparison))
    context = pairs[[column for column in pairs if column not in ("post_id",)]].reset_index(drop=True)
    return pd.concat(pieces, ignore_index=True).merge(context, on="pair_id", validate="many_to_one")


def argument_values(run, pairs, numeric, frames, groups):
    annotation = run / "annotations"
    features = [*groups["all"], *groups["densities"]]
    support = {name: pd.read_parquet(annotation / f"{name}_reply_support.parquet").set_index(REPLY_KEY)
               for name in frames}
    raw_runs = pd.read_parquet(annotation / "run_features.parquet")
    run_ids = raw_runs.melt(
        id_vars=[*REPLY_KEY, "model_name", "extraction_id", "run_number"], value_vars=groups["all"],
        var_name="feature", value_name="raw_annotation",
    ).dropna(subset="raw_annotation").sort_values("run_number")
    valid_ids = run_ids.groupby([*REPLY_KEY, "model_name", "feature"])["extraction_id"].agg(list)
    side_keys = {side: pd.MultiIndex.from_arrays([pairs["post_id"], pairs[f"{side}_comment_id"]], names=REPLY_KEY)
                 for side in ("a", "b")}
    hybrid = pd.read_parquet(annotation / "gemini_first_feature_provenance.parquet").set_index(["feature", "pair_id"])
    pieces = []
    for view in (*frames, "gemini_first"):
        for feature in features:
            base = feature.removesuffix("_per_100_words")
            if view == "gemini_first":
                expected = hybrid.loc[feature].loc[pairs.index]
                source = expected["annotator"]
            else:
                source = pd.Series(view, index=pairs.index)
            block = pd.DataFrame({"pair_id": pairs["pair_id"], "representation": view, "feature": feature,
                                  "evidence_feature": base, "annotator": source})
            for side, keys in side_keys.items():
                val, count, refs = [pd.Series(index=pairs.index, dtype=dtype) for dtype in ("float64", "float64", "object")]
                for name in frames:
                    chosen = source.eq(name).to_numpy()
                    selected = pairs.index[chosen]
                    selected_keys = keys[chosen]
                    values = frames[name][base].loc[selected_keys].to_numpy()
                    if feature != base:
                        values = values / numeric["word_count"].loc[selected_keys].to_numpy() * 100
                    val.loc[selected] = values
                    count.loc[selected] = support[name][base].loc[selected_keys].to_numpy()
                    run_keys = pd.MultiIndex.from_arrays([*(
                        selected_keys.get_level_values(key) for key in REPLY_KEY
                    ), np.repeat(name, len(selected_keys)), np.repeat(base, len(selected_keys))])
                    refs.loc[selected] = pd.Series(valid_ids.reindex(run_keys).tolist(), index=selected, dtype="object")
                block[f"{side}_value"] = val
                block[f"{side}_valid_runs"] = count
                block[f"{side}_evidence_extraction_ids"] = refs
            block["signed_a_minus_b"] = block["a_value"] - block["b_value"]
            if view == "gemini_first":
                np.testing.assert_allclose(block["signed_a_minus_b"], expected["pairwise_difference"], atol=1e-12)
            block["pair_feature_available"] = block["signed_a_minus_b"].notna()
            block["gpt_fallback"] = block["annotator"].eq("gpt") & (view == "gemini_first")
            pieces.append(block)
    return pd.concat(pieces, ignore_index=True)


def export_contributions(pairs, predictions, numeric, frames, artifact, destination):
    groups, p6, bundles = artifact["feature_groups"], artifact["p6_features"], artifact["bundles"]
    gem, _ = annotation_design(pairs, numeric, frames, groups, fallback=False)
    hybrid, _ = annotation_design(pairs, numeric, frames, groups, fallback=True)
    parts = []
    for policy in POLICIES:
        rows = pairs.loc[pairs[policy]]
        selected = predictions.loc[predictions["policy"].eq(policy)].set_index(["model", "pair_id"])
        fits = bundles[policy]
        design = designs(rows, numeric, gem if policy == POLICIES[0] else hybrid, groups, p6, fits["splines"],
                         names=fits["fitted"])
        if policy == POLICIES[2]:
            hybrid_fits = bundles[POLICIES[1]]
            design.update(designs(rows, numeric, hybrid, groups, p6, hybrid_fits["splines"], names=REFERENCES))
        for requested in design:
            sealed = selected.loc[requested].loc[rows.index]
            fallback = sealed["baseline_fallback"]
            fitspecs = [(requested, POLICIES[1] if policy == POLICIES[2] and requested in REFERENCES else policy,
                         ~fallback)]
            if fallback.any():
                fitspecs.append((REFERENCES[requested], policy, fallback))
            for applied, fit_policy, where in fitspecs:
                ids = rows.index[where]
                if ids.empty:
                    continue
                raw = design[applied].loc[ids]
                pipeline = bundles[fit_policy]["fitted"][applied]
                scaler = pipeline.named_steps["standardscaler"]
                logistic = pipeline.named_steps["logisticregression"]
                scaled = scaler.transform(raw)
                beta = logistic.coef_[0]
                log_odds = scaled * beta
                np.testing.assert_allclose(expit(log_odds.sum(axis=1)), sealed.loc[ids, "probability_a_wins"],
                                           atol=1e-12, rtol=0)
                sign = 2 * sealed.loc[ids, "a_wins"].to_numpy() - 1
                width = len(beta)
                parts.append(pd.DataFrame({
                    "policy": policy, "pair_id": ids.repeat(width), "model": requested, "applied_model": applied,
                    "training_policy": fit_policy, "baseline_fallback": bool(applied != requested),
                    "feature": np.tile(raw.columns.to_numpy(), len(ids)),
                    "signed_feature_value": raw.to_numpy().ravel(), "scaled_feature_value": scaled.ravel(),
                    "coefficient": np.tile(beta, len(ids)), "log_odds_contribution_a_wins": log_odds.ravel(),
                    "log_odds_contribution_actual_winner": (log_odds * sign[:, None]).ravel(),
                }))
    pd.concat(parts, ignore_index=True).to_parquet(destination / "feature_log_odds_contributions.parquet", index=False)


def export_evidence(run, destination):
    store = ExtractionStore(run / "results.sqlite3", read_only=True)
    nodes, edges, evidence, checkpoints = [], [], [], []
    with closing(store.connect()) as conn:
        rows = conn.execute("""
            SELECT extraction_id, discussion_id, reply_id, phase, model_name, run_number, status,
                   json_extract(result_json,'$.extraction.nodes') AS nodes,
                   json_extract(result_json,'$.extraction.edges') AS edges,
                   json_extract(result_json,'$.features') AS features
            FROM extractions ORDER BY discussion_id, reply_id, model_name, run_number
        """)
        for row in rows:
            uid = row["extraction_id"]
            checkpoints.append({key: row[key] for key in
                                ("extraction_id", "discussion_id", "reply_id", "phase", "model_name", "run_number", "status")})
            for node in json.loads(row["nodes"] or "[]"):
                nodes.append({"extraction_id": uid, "node_id": node["local_id"], "source": node["source"],
                              "text": node["text"], "roles": node["roles"]})
            for edge in json.loads(row["edges"] or "[]"):
                edges.append({"extraction_id": uid, "source_node_id": edge["source"], "target_node_id": edge["target"],
                              "edge_type": edge["type"], "inferred": edge["inferred"]})
            for feature, fields in json.loads(row["features"] or "{}").items():
                ref = fields.get("evidence") or []
                evidence.append({"extraction_id": uid, "feature": feature, "value": fields["value"],
                                 "feature_status": fields["status"], "extraction_method": fields["extraction"],
                                 "graph_node_ids": ref.get("node_ids", []) if isinstance(ref, dict) else [],
                                 "graph_edge_evidence_json": json.dumps(ref.get("edges", []), ensure_ascii=False)
                                 if isinstance(ref, dict) else "[]",
                                 "text_evidence_json": json.dumps(ref, ensure_ascii=False) if isinstance(ref, list) else "[]"})
    for name, records in {"annotation_checkpoints": checkpoints, "graph_nodes": nodes, "graph_edges": edges,
                          "feature_run_evidence": evidence}.items():
        pd.DataFrame(records).to_parquet(destination / f"{name}.parquet", index=False)


def export(run):
    evaluation = run / "evaluation"
    destination = evaluation / "visualization"
    destination.mkdir(exist_ok=True)
    pairs, predictions = pairs_and_predictions(run, evaluation)
    numeric, frames = annotation_inputs(run)
    bundle = run / "models/frozen_models.joblib"
    if input_fingerprint(bundle) != read(evaluation / "integrity_before_unblinding.json")["model_sha256"]:
        raise ValueError("The model bundle differs from the pre-unblinding seal.")
    artifact = joblib.load(bundle)
    disagreements = disagreement_rows(pairs, predictions)
    for name, frame in {
        "pairs": pairs, "predictions": predictions, "prediction_disagreement": disagreements,
        "pair_argumentative_features": argument_values(run, pairs, numeric, frames, artifact["feature_groups"]),
    }.items():
        frame.to_parquet(destination / f"{name}.parquet", index=False)
    counts = disagreements.groupby(["policy", "model", "reference", "correctness_category"], as_index=False).size()
    counts.to_parquet(destination / "disagreement_counts.parquet", index=False)
    with threadpool_limits(limits=1):
        export_contributions(pairs, predictions, numeric, frames, artifact, destination)
    export_evidence(run, destination)
    json_file(destination / "manifest.json", {
        "features": artifact["feature_groups"], "pairs": len(pairs), "prediction_rows": len(predictions),
        "comparison_rows": len(disagreements),
        "ties": "Exact 0.5 probabilities receive half accuracy credit and use a separate tie-involved category.",
        "orientation": "Signed feature differences use A minus B. Winner log-odds contributions multiply A-win contributions by +1 if A wins and -1 if B wins. The probability of the actual winner is p(A) if A wins and 1-p(A) otherwise.",
        "evidence_join": "Explode side-specific evidence extraction IDs and join feature_run_evidence on extraction_id and evidence_feature (named feature in feature_run_evidence). For graph nodes, explode graph_node_ids and join graph_nodes on extraction_id and node_id.",
        "fallback_contributions": "Decomposes the model actually used, including H1 or H2 for fallback rows.",
        "sha256": {path.name: input_fingerprint(path) for path in sorted(destination.glob("*.parquet"))},
    })
    print(f"Exported {len(pairs)} pairs, {len(predictions):,} predictions and {len(disagreements):,} disagreements.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    export(parser.parse_args().run)
