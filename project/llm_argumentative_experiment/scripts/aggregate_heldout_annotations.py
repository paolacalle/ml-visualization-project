"""Export held-out annotation support and coverage independently of P6 and outcomes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from prepare_heldout_extraction import HELDOUT, json_file
from evaluate_predictive_pilot import REPLY_KEY, input_fingerprint, pair_differences
from freeze_heldout_models import annotation_design, feature_groups
from score_frozen_heldout import annotated_features, pair_index, source_support


def aggregate_run(run, allow_pending):
    recipe = json.loads((run / "extraction_preparation.json").read_text())
    pairs = pair_index(run, recipe)
    numeric = pd.read_parquet(run / "prepared/reply_controls_no_labels.parquet").set_index(REPLY_KEY)
    definitions = yaml.safe_load((run / "protocol/config/features.yaml").read_text())["features"]
    groups = feature_groups(definitions)
    frames, support, slots = annotated_features(run, definitions, allow_pending=allow_pending)
    gemini_values, gemini_source = annotation_design(pairs, numeric, frames, groups, fallback=False)
    hybrid_values, hybrid_source = annotation_design(pairs, numeric, frames, groups, fallback=True)
    outputs = {"run_features": slots, **{f"{name}_reply_features": matrix.reset_index()
                                         for name, matrix in frames.items()},
               **{f"{name}_reply_support": matrix.reset_index() for name, matrix in support.items()}}
    coverage = {}
    for label, matrix, source in (("gemini_complete", gemini_values, gemini_source),
                                  ("gemini_first", hybrid_values, hybrid_source)):
        observed = matrix[groups["all"]].notna()
        provenance = source_support(pairs, source, support).merge(
            matrix.rename_axis("pair_id").reset_index().melt(
                id_vars="pair_id", var_name="feature", value_name="pairwise_difference",
            ), on=["pair_id", "feature"], validate="one_to_one",
        )
        selected = provenance.loc[provenance["feature"].isin(groups["all"])]
        coverage[label] = {
            "pairs": len(pairs), "complete_pairs": int(observed.all(axis=1).sum()),
            "pairs_with_a_valid_feature": int(observed.any(axis=1).sum()),
            "valid_pair_feature_slots": int(observed.sum().sum()), "possible_pair_feature_slots": observed.size,
            "gpt_fallback_pair_feature_slots": int(selected["gpt_fallback"].sum()),
        }
        outputs[f"{label}_feature_provenance"] = provenance
        outputs[f"{label}_feature_coverage"] = provenance.groupby("feature", as_index=False).agg(
            valid_pairs=("annotator", "count"), gpt_fallback_pairs=("gpt_fallback", "sum"),
            total_pairs=("pair_id", "size"),
        )
    # A pure GPT count is useful for auditing annotation availability independently of fallback.
    gpt_valid = pair_differences(pairs, frames["gpt"][groups["all"]]).notna()
    coverage["gpt_only"] = {"pairs": len(pairs), "complete_pairs": int(gpt_valid.all(axis=1).sum()),
                            "valid_pair_feature_slots": int(gpt_valid.sum().sum())}
    pending = int(slots["status"].eq("pending").sum())
    by_model = {model: block["status"].value_counts().to_dict() for model, block in slots.groupby("model_name")}
    report = {"complete": pending == 0, "pending": pending, "run_statuses": by_model, "coverage": coverage,
              "scheduled_extractions": len(slots), "outcomes_loaded": False,
              "input_manifest_sha256": recipe["manifest_sha256"]}
    dest = run / ("annotation_progress" if allow_pending else "annotations")
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as stage:
        for key, value in outputs.items():
            value.to_parquet(Path(stage) / f"{key}.parquet", index=False)
        report["exports_sha256"] = {path.name: input_fingerprint(path) for path in Path(stage).glob("*.parquet")}
        json_file(Path(stage) / "annotation_coverage.json", report)
        for path in sorted(Path(stage).iterdir(), key=lambda item: item.name == "annotation_coverage.json"):
            path.replace(dest / path.name)
    print(json.dumps({key: report[key] for key in ("complete", "pending", "run_statuses", "coverage")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    parser.add_argument("--allow-pending", action="store_true", help="Produce a separately labeled progress snapshot.")
    args = parser.parse_args()
    aggregate_run(args.run, args.allow_pending)
