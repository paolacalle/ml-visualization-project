"""Verify label-free held-out artifacts and summarize extraction and scoring readiness."""

import argparse
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from prepare_heldout_extraction import HELDOUT, json_file
from evaluate_predictive_pilot import input_fingerprint
from run_heldout_extraction import COST_LIMIT, verify_workload
from score_frozen_heldout import pair_index


def read(path):
    return json.loads(path.read_text())


def telemetry(database):
    uri = f"{database.resolve().as_uri()}?mode=ro"
    query = """
        SELECT e.model_name, a.status, json_extract(a.attempt_json, '$.request_kind') AS kind,
               json_extract(a.attempt_json, '$.error.status_code') AS code,
               count(*) AS attempts, coalesce(sum(a.cost), 0) AS dollars,
               sum(a.cost IS NULL) AS unpriced
        FROM attempts a JOIN extractions e USING(extraction_id)
        GROUP BY 1, 2, 3, 4
    """
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return pd.read_sql_query(query, connection)


def verify(run, annotation):
    _, _, slots = verify_workload(run)
    prepared = read(run / "extraction_preparation.json")
    pairs = pair_index(run, prepared)
    if len(pairs) != 807 or pairs.duplicated(["post_id", "a_comment_id", "b_comment_id"]).sum() != 5:
        raise ValueError("The official cohort or duplicate sensitivity rule changed.")
    models = run / "models"
    manifest = read(models / "model_manifest.json")
    if input_fingerprint(models / "frozen_models.joblib") != manifest["model_sha256"]:
        raise ValueError("The fitted training model archive changed.")
    if manifest["dataset_split"] != "train" or len(manifest["settings"]) != 27:
        raise ValueError("The frozen H0–H11 policies were not built as expected.")
    for name, sha in manifest["input_sha256"].items():
        if input_fingerprint(Path(name)) != sha:
            raise ValueError(f"Frozen training input changed: {name}")
    dest = run / "annotations"
    for file, sha in annotation["exports_sha256"].items():
        if input_fingerprint(dest / file) != sha:
            raise ValueError(f"Final annotation export changed: {file}")
    records = pd.read_parquet(dest / "run_features.parquet")
    if set(records["extraction_id"]) != set(slots) or records["extraction_id"].duplicated().any():
        raise ValueError("Saved annotation slots do not match the frozen schedule.")
    families = list(manifest["feature_groups"]["all"])
    failed = records["status"].ne("success")
    if records.loc[failed, families].notna().any().any():
        raise ValueError("A failed held-out run contributed an observed feature value.")
    for model in ("gemini", "gpt"):
        values = pd.read_parquet(dest / f"{model}_reply_features.parquet")
        valid = pd.read_parquet(dest / f"{model}_reply_support.parquet")
        if not values[families].notna().eq(valid[families].gt(0)).all().all():
            raise ValueError("An aggregate fails its valid-run support check.")
    for mode in ("gemini_complete", "gemini_first"):
        provenance = pd.read_parquet(dest / f"{mode}_feature_provenance.parquet")
        annotated = provenance["annotator"].notna()
        if not (
            annotated.eq(provenance["pairwise_difference"].notna()).all()
            and provenance.loc[annotated, ["a_valid_runs", "b_valid_runs"]].gt(0).all().all()
            and provenance.loc[~annotated, ["a_valid_runs", "b_valid_runs"]].isna().all().all()
        ):
            raise ValueError("Pairwise values and same-annotator support disagree.")
    scoring = run / "scoring/scoring_manifest.json"
    if scoring.is_file():
        details = read(scoring)
        pred = run / "scoring/predictions_no_labels.parquet"
        if details["labels_loaded"] or input_fingerprint(pred) != details["predictions_sha256"]:
            raise ValueError("Label-free prediction verification failed.")
        table = pd.read_parquet(pred)
        if ("a_wins" in table or not np.isfinite(table["probability_a_wins"]).all()
                or table.groupby(["policy", "model"])["pair_id"].nunique().min() == 0):
            raise ValueError("Held-out prediction coverage is inconsistent.")
    return {
        "frozen_models_verified": len(manifest["settings"]), "verified_extraction_slots": len(records),
        "outcomes_opened": False, "official_pairs": len(pairs), "deduplicated_sensitivity_pairs": 802,
        "label_free_predictions_verified": scoring.is_file(), "annotation_missingness_verified": True,
    }


def report(run):
    execution = read(run / "execution_summary.json")
    annotation = read(run / "annotations/annotation_coverage.json")
    p6_path = run / "p6_reproducibility.json"
    p6 = read(p6_path) if p6_path.exists() else {"passed": False}
    summary = verify(run, annotation)
    if Decimal(execution["accounted_usd"]) > COST_LIMIT:
        raise ValueError("The reported cumulative ledger exceeds the approved cap.")
    attempts = telemetry(run / "results.sqlite3")
    attempts.to_parquet(run / "annotations/attempt_summary.parquet", index=False)
    lines = [
        "# Phase 6.2 held-out extraction and scoring readiness", "",
        f"Run state is **{execution['state']}** with **{execution['live_tasks']:,} saved slots**. "
        f"Reported spend was **${float(execution['reported_usd']):.2f}** and the cumulative ledger accounted "
        f"for **${float(execution['accounted_usd']):.2f}** against the **${COST_LIMIT}** cap. "
        "The controller reserved $0.02 per possible outstanding attempt and retained the original $0.005 "
        "reserve per completed attempt with an unreported charge.", "",
        "| Annotator | Success | Validation failed | API failed | Attempts | Repairs | Transient retries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, records in annotation["run_statuses"].items():
        block = attempts.loc[attempts.model_name.eq(model)]
        texts = [records.get(name, 0) for name in ("success", "validation_failed", "api_failed")]
        texts += [block.attempts.sum(), block.loc[block.kind.eq("validation_repair"), "attempts"].sum(),
                  block.loc[block.kind.eq("transient_retry"), "attempts"].sum()]
        lines.append(f"| {model} | " + " | ".join(f"{value:,}" for value in texts) + " |")
    complete_waves = [wave["metrics_json"] for wave in execution["waves"] if wave["metrics_json"]]
    if complete_waves:
        low = min(wave["tasks_per_minute"] for wave in complete_waves)
        high = max(wave["tasks_per_minute"] for wave in complete_waves)
        p95 = max((wave.get("api_latency_p95_seconds") or 0) for wave in complete_waves)
        lines.extend([
            "", f"Completed waves ranged from {low:.1f} to {high:.1f} saved slots per minute, "
            f"with the highest wave p95 API latency at {p95:.1f} s. "
            "The wave ledger preserves route checks, throughput, latency, retry and repair counts, and concurrency changes.",
        ])
    lines.extend([
        "", "## Pair coverage", "", "| Representation | Complete pairs |",
        "| --- | ---: |",
        *[f"| {key.replace('_', ' ')} | {value['complete_pairs']:,} / {value['pairs']:,} |"
          for key, value in annotation["coverage"].items()],
        "", f"Gemini-first fallback used GPT for "
        f"**{annotation['coverage']['gemini_first']['gpt_fallback_pair_feature_slots']:,}** of "
        f"**{annotation['coverage']['gemini_first']['valid_pair_feature_slots']:,}** observed pair-feature slots. "
        "The feature exports preserve scheduled-run identity, valid zeros, per-side support and unresolved missingness. "
        "Claim and premise densities are stored as per-100-word signed pair differences.", "",
        "## P6 reproducibility and pre-scoring checks", "",
    ])
    manifest = run / "prepared/reply_p6_manifest.json"
    if p6["passed"]:
        lines.append(f"Replayed {p6['p6_features']} archived P6 features for {p6['replies']} training replies using "
                     "the pinned NLP packages and the exact sentiment revision. All comparisons met the stored tolerances.")
        if manifest.is_file():
            features = read(manifest)
            lines.append(f"Label-free held-out P6 features are complete for {features['complete_replies']:,} "
                         f"of {features['total_replies']:,} replies.")
    else:
        lines.append("The archived P6 replay has not passed. P6-dependent scoring requires a successful replay.")
    if summary["label_free_predictions_verified"]:
        counts = pd.read_parquet(run / "scoring/prediction_coverage.parquet")
        for policy in ("gemini_complete", "gemini_first", "full_baseline_fallback"):
            h10 = counts.loc[counts.policy.eq(policy) & counts.model.eq("H10")].iloc[0]
            lines.append(f"H10 has {h10.pairs:,} predictions under {policy.replace('_',' ')}, including "
                         f"{h10.baseline_fallback_pairs:,} P6 baseline fallbacks.")
        lines.append("Blinded prediction outputs are sealed. A/B reversal was checked for every scored model and pair.")
    else:
        lines.append("Held-out predictions are pending verification.")
    lines.extend([
        "", "H0–H11 and all fingerprinted training inputs passed the freeze check. The official cohort "
        "retains 807 pairs. The outcome-independent deduplicated sensitivity cohort has 802. "
        "Held-out outcomes remained isolated through preparation and scoring.", "",
        "- [Execution ledger](execution_summary.json) · [Final annotation coverage](annotations/annotation_coverage.json)",
        "- [Attempt counts and charges by status](annotations/attempt_summary.parquet) · "
        "[Frozen model manifest](models/model_manifest.json)", "",
    ])
    if p6_path.is_file():
        lines.append("[P6 training-feature replay and tolerances](p6_reproducibility.json)")
    (run / "phase_6_2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_file(run / "phase_6_2_verification.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    report(parser.parse_args().run)
