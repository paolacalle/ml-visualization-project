"""Future offline scoring of approved held-out checkpoint exports and frozen models."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
import yaml

from prepare_heldout_extraction import HELDOUT, PHASE, checked_table, json_file
from prepare_pilot import verify_snapshot
from evaluate_full_gemini import compare
from evaluate_predictive_pilot import REPLY_KEY, input_fingerprint, paired
from feature_aggregator import aggregate, feature_arrays
from feature_exporter import _valid_values
from freeze_heldout_models import BASELINES, COMPARISONS, POLICIES, REFERENCES, annotation_design, designs
from storage import ExtractionStore

PAIR_FIELDS = ["pair_id", "post_id", "a_comment_id", "b_comment_id", "length_regime"]


def annotated_features(run, definitions, *, allow_pending=False):
    identities = run / "scheduled_extraction_ids.parquet"
    preparation = json.loads((run / "extraction_preparation.json").read_text())
    if input_fingerprint(identities) != preparation["extraction_ids_sha256"]:
        raise ValueError("Scheduled extraction IDs differ from the frozen plan.")
    plan = pd.read_parquet(identities).set_index("extraction_id")
    database = run / "results.sqlite3"
    if not database.is_file():
        raise FileNotFoundError("Held-out extraction has not supplied its checkpoint database.")
    protocol, routes = preparation["heldout_protocol_hashes"], preparation["routes"]
    rows = []
    seen = set()
    with closing(ExtractionStore(database, read_only=True).connect()) as conn:
        for row in conn.execute("SELECT extraction_id, phase, model_name, result_json FROM extractions"):
            uid = row["extraction_id"]
            if uid not in plan.index or row["phase"] != PHASE or uid in seen:
                raise ValueError("Checkpoint identity lies outside the frozen held-out manifest.")
            seen.add(uid)
            expected = plan.loc[uid]
            payload = json.loads(row["result_json"])
            if ((payload["discussion_id"], payload["reply_id"], row["model_name"], payload["run_number"]) !=
                    (expected.discussion_id, expected.reply_id, expected.model_name, expected.run_number)
                    or payload["config_hash"] != protocol["config_hash"]
                    or payload["prompt_hash"] != protocol["system_prompt_hash"]
                    or payload["schema_hash"] != protocol["schema_hash"]
                    or payload["user_prompt_hash"] != expected.user_prompt_hash):
                raise ValueError("Checkpoint protocol identity differs from the manifest.")
            response = payload.get("response") or {}
            if response.get("provider") and [response["provider"], response["returned_model"]] != routes[expected.model_name]:
                raise ValueError("Checkpoint reports a route outside the frozen plan.")
            rows.append({**expected.to_dict(), "extraction_id": uid, "status": payload["status"],
                         "attempt_count": len(payload["attempts"]), **_valid_values(payload, definitions)})
    if len(seen) != len(plan) and not allow_pending:
        raise ValueError(f"Extraction is incomplete for {len(plan)-len(seen):,} planned slots.")
    if allow_pending:
        for uid, expected in plan.loc[~plan.index.isin(seen)].iterrows():
            rows.append({**expected.to_dict(), "extraction_id": uid, "status": "pending",
                         "attempt_count": 0, **dict.fromkeys(definitions)})
    runs = pd.DataFrame(rows)
    frames, support = {}, {}
    for model, size in (("gemini", 3), ("gpt", 1)):
        keys, all_runs = feature_arrays(runs, list(definitions), [model], size)
        observed = aggregate(all_runs[model])
        frames[model] = pd.DataFrame(observed.mean, index=keys, columns=list(definitions))
        support[model] = pd.DataFrame(observed.valid_runs, index=keys, columns=list(definitions))
    return frames, support, runs


def source_support(pairs, chosen, support):
    keys = {
        side: pd.MultiIndex.from_arrays([pairs.post_id, pairs[f"{side}_comment_id"]])
        for side in ("a", "b")
    }
    fields = []
    for feature in chosen:
        source = chosen[feature]
        name = feature.removesuffix("_per_100_words")
        sides = {}
        for side, index in keys.items():
            first = pd.Series(support["gemini"][name].reindex(index).to_numpy(), index=pairs.index)
            second = pd.Series(support["gpt"][name].reindex(index).to_numpy(), index=pairs.index)
            sides[f"{side}_valid_runs"] = first.where(source.eq("gemini"), second.where(source.eq("gpt")))
        fields.append(pd.DataFrame({"pair_id": pairs.pair_id, "feature": feature, "annotator": source,
                                    "gpt_fallback": source.eq("gpt"), **sides}))
    return pd.concat(fields, ignore_index=True)


def pair_index(run, config):
    for name, digest in config["label_free_metadata_sha256"].items():
        if input_fingerprint(run / "prepared" / name) != digest:
            raise ValueError(f"Frozen label-free metadata changed: {name}")
    return pd.read_parquet(run / "prepared/pair_index_no_labels.parquet").set_index("pair_id", drop=False)


def frozen_probabilities(pairs, numeric, frames, artifact):
    groups, p6, bundles = artifact["feature_groups"], artifact["p6_features"], artifact["bundles"]
    gem, gem_source = annotation_design(pairs, numeric, frames, groups, fallback=False)
    hybrid, hybrid_source = annotation_design(pairs, numeric, frames, groups, fallback=True)
    policies = {name: (matrix, mask) for name, matrix, mask in (
        ("gemini_complete", gem, gem[groups["all"]].notna().all(axis=1)),
        ("gemini_first", hybrid, hybrid[groups["all"]].notna().all(axis=1)),
        ("full_baseline_fallback", hybrid, pd.Series(True, index=pairs.index)),
    )}
    report = []
    packet = {}
    for policy, (matrix, eligible) in policies.items():
        subset = pairs.loc[eligible]
        fits = bundles[policy]
        models = designs(
            subset, numeric, matrix, groups, p6, fits["splines"], names=fits["fitted"],
        ) if len(subset) else {}
        if policy == "full_baseline_fallback":
            augmenter = bundles["gemini_first"]
            models.update(designs(subset, numeric, matrix, groups, p6, augmenter["splines"], names=REFERENCES))
        result = pd.DataFrame(index=subset.index)
        for name, design in models.items():
            trained_by = "gemini_first" if policy == "full_baseline_fallback" and name in REFERENCES else policy
            fitted = bundles[trained_by]["fitted"][name]
            result[name] = np.nan
            observed = design.notna().all(axis=1)
            if observed.any():
                p = fitted.predict_proba(design.loc[observed])[:, 1]
                np.testing.assert_allclose(p + fitted.predict_proba(-design.loc[observed])[:, 1], 1, atol=1e-12, rtol=0)
                result.loc[observed, name] = p
            if name in BASELINES and not observed.all():
                raise ValueError(f"{name} is unavailable for some eligible pairs. Verify the frozen P6/control inputs.")
            fallback = pd.Series(False, index=subset.index)
            if policy == "full_baseline_fallback" and name in REFERENCES:
                fallback = ~observed
                result[name] = result[name].fillna(result[REFERENCES[name]])
            report.append(subset[PAIR_FIELDS].assign(
                policy=policy, model=name, probability_a_wins=result[name], baseline_fallback=fallback,
            ))
        packet[policy] = {"eligible_pairs": len(subset), "total_pairs": len(pairs)}
    return pd.concat(report, ignore_index=True), packet, {"gemini_complete": gem_source, "gemini_first": hybrid_source}


def score(run):
    model_dir = run / "models"
    manifest = json.loads((model_dir / "model_manifest.json").read_text())
    model_file = model_dir / "frozen_models.joblib"
    if manifest["sklearn_version"] != sklearn_version or input_fingerprint(model_file) != manifest["model_sha256"]:
        raise ValueError("Frozen model bundle differs from its manifest.")
    verify_snapshot(run / "protocol")
    config = json.loads((run / "extraction_preparation.json").read_text())
    if input_fingerprint(run / "task_manifest.parquet") != config["manifest_sha256"]:
        raise ValueError("The frozen extraction plan differs from the held-out checkpoint schedule.")
    p6_path = run / "prepared/reply_p6_no_labels.parquet"
    p6_meta = json.loads(p6_path.with_name("reply_p6_manifest.json").read_text())
    if p6_meta["labels_read"] or input_fingerprint(p6_path) != p6_meta["sha256"]:
        raise ValueError("P6 inputs are outside their verified label-free manifest.")
    replay = run / "p6_reproducibility.json"
    if p6_meta.get("p6_replay_sha256") != input_fingerprint(replay) or not json.loads(replay.read_text())["passed"]:
        raise ValueError("P6 scoring requires a successful archived feature replay.")
    numeric = pd.read_parquet(p6_path).set_index(REPLY_KEY)
    if list(numeric.columns) != manifest["p6_features"]:
        raise ValueError("Invalid P6 feature schema.")
    pairs = pair_index(run, config)
    definitions = yaml.safe_load((run / "protocol/config/features.yaml").read_text())["features"]
    frames, support, runs = annotated_features(run, definitions)
    if set(numeric.index) != set(frames["gemini"].index):
        raise ValueError("Label-free P6 and extracted reply keys differ.")
    artifact = joblib.load(model_file)
    scored, coverage, provenance = frozen_probabilities(pairs, numeric, frames, artifact)
    destination = run / "scoring"
    destination.mkdir(exist_ok=True)
    scored.to_parquet(destination / "predictions_no_labels.parquet", index=False)
    runs.to_parquet(destination / "run_features.parquet", index=False)
    observed = pd.concat([source_support(pairs, frame, support).assign(policy=policy)
                          for policy, frame in provenance.items()], ignore_index=True)
    observed.to_parquet(destination / "pair_feature_provenance.parquet", index=False)
    for model, matrix in support.items():
        matrix.reset_index().to_parquet(destination / f"{model}_feature_support.parquet", index=False)
    splits = scored.groupby(["policy", "model"], as_index=False).agg(
        pairs=("pair_id", "size"), baseline_fallback_pairs=("baseline_fallback", "sum"),
    )
    feature_coverage = observed.groupby(["policy", "feature"], as_index=False).agg(
        observed_pairs=("annotator", "count"), gpt_fallback_pairs=("gpt_fallback", "sum"), total_pairs=("pair_id", "size"),
    )
    splits.to_parquet(destination / "prediction_coverage.parquet", index=False)
    feature_coverage.to_parquet(destination / "feature_coverage.parquet", index=False)
    json_file(destination / "scoring_manifest.json", {
        "predictions_sha256": input_fingerprint(destination / "predictions_no_labels.parquet"),
        "model_sha256": manifest["model_sha256"], "p6_sha256": p6_meta["sha256"],
        "labels_loaded": False, "coverage": coverage,
    })


def published_labels(run, pairs):
    loader = paired.import_script("published_pairs", paired.PAIR_SCRIPT)
    builder = paired.import_script("branch_builder", loader.BUILDER)
    metadata = builder.manifest(builder.METADATA)
    audit = json.loads((run / "dataset_audit.json").read_text())
    if audit["archive_sha256"] != metadata["raw_archive"]["sha256"]:
        raise ValueError("The published labels come from a different archive.")
    files = {}
    threads = checked_table(builder.METADATA, metadata, "threads/split=heldout",
                            ["pair_id", "thread_id", "outcome"], files)
    openings = checked_table(builder.METADATA, metadata, "thread_comments/split=heldout",
                             ["thread_id", "comment_id", "position"], files)
    labels = threads.merge(openings.loc[openings.position.eq(0)], on="thread_id", validate="one_to_one")
    labels = labels.loc[labels.pair_id.isin(pairs.index)]
    if not labels.groupby("pair_id")["outcome"].apply(lambda values: sorted(values) == ["negative", "positive"]).all():
        raise ValueError("The official labels do not contain a unique outcome for each frozen side.")
    winner = labels.loc[labels.outcome.eq("positive")].set_index("pair_id")["comment_id"].reindex(pairs.index)
    if not (winner.eq(pairs.a_comment_id) | winner.eq(pairs.b_comment_id)).all():
        raise ValueError("The official outcomes do not align with the blinded pair sides.")
    return winner.eq(pairs.a_comment_id).astype(int)


def evaluate(run):
    scored = run / "scoring/predictions_no_labels.parquet"
    metadata = json.loads(scored.with_name("scoring_manifest.json").read_text())
    if metadata["labels_loaded"] or metadata["predictions_sha256"] != input_fingerprint(scored):
        raise ValueError("Predictions must be frozen before opening outcomes.")
    predictions = pd.read_parquet(scored)
    pairs = pair_index(run, json.loads((run / "extraction_preparation.json").read_text()))
    pairs["a_wins"] = published_labels(run, pairs)
    pairs["fold"] = pd.array([pd.NA] * len(pairs), dtype="Int64")
    duplicate = pairs.duplicated(["post_id", "a_comment_id", "b_comment_id"])
    cohorts = {"all": pairs.index, **{str(regime): group.index for regime, group in pairs.groupby("length_regime")},
               "unique_unordered_pairs": pairs.index[~duplicate]}
    metrics, intervals, skipped = [], [], []
    for policy, frame in predictions.groupby("policy"):
        wide = frame.pivot(index="pair_id", columns="model", values="probability_a_wins").dropna()
        for cohort, ids in cohorts.items():
            same = wide.loc[wide.index.intersection(ids)]
            rows = pairs.loc[same.index]
            if rows["a_wins"].nunique() != 2:
                skipped.append({"policy": policy, "cohort": cohort, "pairs": len(rows), "reason": "fewer than two outcomes"})
                continue
            m, d, _ = compare(rows, same, COMPARISONS, cohort=cohort, method="independent_heldout", half_credit_ties=True)
            metrics.extend({**record, "policy": policy} for record in m)
            intervals.extend({**record, "policy": policy} for record in d)
    output = run / "evaluation"
    output.mkdir(exist_ok=True)
    heldout = pd.DataFrame(metrics)
    if heldout.empty:
        raise ValueError("No eligible held-out comparison cohort has both outcomes.")
    train = pd.read_parquet(run / "models/training_cv_performance.parquet")
    overview = heldout.loc[heldout["cohort"].eq("all")].merge(
        train.rename(columns={"cohort": "policy"})[["policy", "model", "metric", "estimate", "pairs"]],
        on=["policy", "model", "metric"], suffixes=("_heldout", "_training_cv"), validate="one_to_one",
    )
    heldout.to_parquet(output / "performance.parquet", index=False)
    pd.DataFrame(intervals).to_parquet(output / "paired_intervals.parquet", index=False)
    overview.to_parquet(output / "training_vs_heldout.parquet", index=False)
    json_file(output / "evaluation_manifest.json", {
        **metadata, "primary": {"policy": POLICIES[0], "cohort": "all", "model": "H10", "reference": "H2",
                                "metric": "log_loss"},
        "skipped_cohorts": skipped, "label_join_occurred_after_frozen_scoring": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "evaluate"))
    parser.add_argument("--run", type=Path, default=HELDOUT)
    args = parser.parse_args()
    (score if args.action == "score" else evaluate)(args.run)
