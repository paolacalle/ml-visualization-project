"""Describe training-only argumentative features and their linguistic correlations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_argumentative_features import CONFIG, load_discovery_inputs
from evaluate_full_gemini import P6
from evaluate_predictive_pilot import IDENTIFIERS, REPLY_KEY, discussion_weights, input_fingerprint, paired
from prepare_full_training import FULL
from config_loader import load_yaml
from dataset_loader import DEFAULT_PAIRS
from feature_aggregator import ratio


def training_recipe(folder):
    data = json.loads((folder / "results.json").read_text())
    if data["split"] != "train":
        raise ValueError(f"Expected a training-only linguistic source at {folder}.")
    return data


def reply_linguistics(assignments, archive, baseline):
    """Reconstruct all reply-level P6 columns and verify their archived A-minus-B differences."""
    root = paired.DATA
    p6 = training_recipe(baseline)
    models = baseline.parents[1]
    p4 = training_recipe(models / "p2_plus_reply_timing_and_external_link" / p6["p4_run"])
    timing = training_recipe(models / "p2_plus_reply_timing" / p4["baseline_run"])
    zipf = training_recipe(models / "p2_word_count_and_content_word_zipf_differences" / timing["baseline_run"])
    timing_path = root / "reply-timing" / timing["timing_input_run"]
    zipf_path = root / "word-frequency-sensitivity" / zipf["input_run"]
    link_path = root / "external-links" / p4["link_input_run"]
    strategy_path = root / "paired-linguistic-strategies" / p6["strategy_run"]
    for folder in (timing_path, zipf_path, link_path, strategy_path):
        training_recipe(folder)

    def read(path, columns):
        frame = pd.read_parquet(path, columns=[*IDENTIFIERS, *columns]).set_index("pair_id", drop=False)
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate linguistic pair keys in {path}.")
        frame = frame.loc[assignments.index]
        pd.testing.assert_frame_equal(frame[IDENTIFIERS], assignments[IDENTIFIERS])
        sources.append(path)
        return frame

    sources = []
    sides = ("a", "b")
    stem_names = [name.removeprefix("a_minus_b_") for name in p6["features"]]
    strategy = [
        name for name in stem_names if name not in {
            "word_count", "log1p_reply_delay_minutes", "mean_content_word_zipf", "has_external_link",
        }
    ]
    length = read(DEFAULT_PAIRS, [f"{side}_word_count" for side in sides])
    reply_delay = read(timing_path / "paired_scores.parquet", [f"{side}_reply_delay_minutes" for side in sides])
    word_zipf = read(zipf_path / "paired_scores.parquet", [f"content_words_{side}" for side in sides])
    links = read(link_path / "paired_scores.parquet", [f"{side}_has_external_link" for side in sides])
    strategies = read(strategy_path / "pair_strategy_scores.parquet", [
        f"{side}_{feature}" for side in sides for feature in strategy
    ])
    raw = {}
    for side in sides:
        raw[side] = pd.DataFrame({
            "word_count": length[f"{side}_word_count"],
            "log1p_reply_delay_minutes": np.log1p(reply_delay[f"{side}_reply_delay_minutes"]),
            "mean_content_word_zipf": word_zipf[f"content_words_{side}"],
            "has_external_link": links[f"{side}_has_external_link"],
            **{feature: strategies[f"{side}_{feature}"] for feature in strategy},
        }, index=assignments.index)[stem_names].astype(float)
    deltas = raw["a"] - raw["b"]
    # P6 subtracts the archived float32 cosine scores before widening the result.
    deltas["op_cosine"] = strategies["a_op_cosine"] - strategies["b_op_cosine"]
    np.testing.assert_allclose(deltas, archive[p6["features"]], atol=1e-10, rtol=1e-10)
    replies = pd.concat([
        raw[side].assign(discussion_id=assignments["post_id"], reply_id=assignments[f"{side}_comment_id"])
        for side in sides
    ], ignore_index=True)
    if replies.groupby(REPLY_KEY)[stem_names].nunique(dropna=False).gt(1).any().any():
        raise ValueError("A reply has conflicting archived linguistic measurements.")
    return replies.drop_duplicates(REPLY_KEY).set_index(REPLY_KEY).sort_index(), sources


def correlations(left, right, model, level):
    if not left.index.is_unique or not right.index.is_unique or set(left.index) != set(right.index):
        raise ValueError(f"The {level} linguistic and argumentative keys differ.")
    right = right.reindex(left.index)
    rows = []
    for feature in left:
        for target in right:
            sample = pd.concat([left[feature].rename("feature"), right[target].rename("target")], axis=1).dropna()
            if len(sample) > 1 and sample.nunique().gt(1).all():
                pearson = sample["feature"].corr(sample["target"])
                ranks = sample.rank()
                spearman = ranks["feature"].corr(ranks["target"])
            else:
                pearson = spearman = np.nan
            rows.append({
                "model": model, "level": level, "feature": feature, "linguistic_feature": target,
                "observations": len(sample), "pearson_r": pearson, "spearman_rho": spearman,
            })
    return pd.DataFrame(rows)


def describe(assignments, matrices, differences, features):
    weights = np.array(list(discussion_weights(assignments["post_id"])))
    outcome_sign = np.where(assignments["a_wins"].eq(1), 1, -1)[:, None]
    summaries, distributions, winner_comparisons = [], [], []
    for model, frame in matrices.items():
        oriented = differences[model].to_numpy() * outcome_sign
        valid = np.isfinite(oriented)
        bootstrap_means = ratio(weights @ np.where(valid, oriented, 0), weights @ valid)
        for j, name in enumerate(features):
            aggregate = frame[name].dropna()
            winner = oriented[valid[:, j], j]
            low, high = np.nanquantile(bootstrap_means[:, j], [0.025, 0.975])
            summaries.append({
                "model": model, "feature": name, "type": features[name]["type"],
                "scheduled_runs": 3 if model == "gemini" else 1,
                "replies": len(frame), "observed_replies": len(aggregate),
                "reply_missingness": 1 - len(aggregate) / len(frame),
                "aggregate_nonzero_prevalence": aggregate.ne(0).mean(),
                "mean": aggregate.mean(), "variance": aggregate.var(ddof=1),
                "minimum": aggregate.min(), "p25": aggregate.quantile(.25),
                "median": aggregate.median(), "p75": aggregate.quantile(.75), "maximum": aggregate.max(),
                "eligible_pairs": len(winner), "pair_coverage": len(winner) / len(assignments),
            })
            distributions.extend({
                "model": model, "feature": name, "value": float(value), "replies": int(n),
            } for value, n in aggregate.value_counts().sort_index().items())
            winner_comparisons.append({
                "model": model, "feature": name, "eligible_pairs": len(winner),
                "mean_winner_minus_loser": np.mean(winner), "median_winner_minus_loser": np.median(winner),
                "winner_higher": int((winner > 0).sum()), "loser_higher": int((winner < 0).sum()),
                "ties": int((winner == 0).sum()), "ci_low": low, "ci_high": high,
            })
    return [pd.DataFrame(rows) for rows in (summaries, distributions, winner_comparisons)]


def audit(run, baseline, configuration, output):
    recipe = load_yaml(configuration)
    model_config = load_yaml(configuration.parent / recipe["model_selection_config"])
    assignments, archive, base, features, matrices, differences = load_discovery_inputs(run, baseline, model_config)
    reply_features, linguistic_sources = reply_linguistics(assignments, archive, baseline)
    signed_p6 = base["p6"].rename(columns=lambda name: name.removeprefix("a_minus_b_"))
    with threadpool_limits(limits=1):
        descriptive, distribution, winning = describe(assignments, matrices, differences, features)
        corr = pd.concat([
            table for model in matrices for table in (
                correlations(matrices[model], reply_features, model, "reply"),
                correlations(differences[model], signed_p6, model, "signed_pair"),
            )
        ], ignore_index=True)

    audit_source = run / "predictive/audit"
    repeat = pd.read_parquet(audit_source / "repeated_run_agreement.parquet")
    between = pd.read_parquet(audit_source / "cross_model_disagreement.parquet")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "feature_summary": descriptive, "observed_distributions": distribution,
        "winner_loser_differences": winning, "linguistic_correlations": corr,
        "repeated_run_agreement": repeat, "cross_model_agreement": between,
    }.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    (output / "audit_protocol.json").write_text(json.dumps({
        "source_split": "train", "replies": len(reply_features), "pairs": len(assignments),
        "correlation_levels": ["deduplicated reply", "archived signed A-minus-B pair"],
        "linguistic_source_hashes": {str(path): input_fingerprint(path) for path in linguistic_sources},
        "repeat_agreement_source": str(audit_source / "repeated_run_agreement.parquet"),
        "cross_model_agreement_source": str(audit_source / "cross_model_disagreement.parquet"),
    }, indent=2) + "\n")
    top = corr.loc[corr["linguistic_feature"].eq("word_count")].assign(
        magnitude=lambda frame: frame["spearman_rho"].abs()
    ).sort_values("magnitude", ascending=False).groupby(["model", "level"], sort=False).head(3)
    lines = [
        "# Argumentative feature exploratory audit", "",
        f"All 25 features were summarized for Gemini's three-run aggregate and GPT's single run across "
        f"{len(reply_features):,} unique replies and {len(assignments):,} matched training pairs.",
        "Reply-level P6 variables were reconstructed from archived side-level measurements. "
        "Their signed differences reproduce the P6 inputs. Pearson and Spearman correlations use "
        "pairwise observed values and report the number of observations.",
        "Winner-minus-loser differences are descriptive. Their intervals resample discussions. "
        "Binary positive agreement, ordinal weighted agreement, and count absolute differences "
        "are available in the agreement tables. GPT repeat reliability is labeled as pilot evidence.", "",
        "## Largest absolute Spearman correlations with word count", "",
        "| Annotator | Level | Feature | Spearman correlation | Observations |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for row in top.itertuples():
        lines.append(f"| {row.model} | {row.level.replace('_',' ')} | {row.feature} | "
                     f"{row.spearman_rho:+.3f} | {row.observations:,} |")
    lines.extend([
        "", "The exported correlation table includes log-transformed reply timing and all ten P6 predictors. "
        "Reply-level and signed-pair estimates describe distinct units of comparison. These associations "
        "do not establish a causal relationship with length or persuasion.", "",
    ])
    (output / "feature_exploration_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved the reply and signed-pair feature audit to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit(args.run, args.baseline, args.config, args.output or args.run / "predictive/feature_discovery/exploratory")
