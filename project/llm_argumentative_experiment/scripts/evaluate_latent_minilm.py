"""Benchmark one offline MiniLM reply representation on the archived training folds."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from audit_argumentative_discovery import reply_linguistics
from config_loader import load_yaml
from evaluate_final_explicit import CONFIG
from evaluate_full_gemini import BASELINES, P6, compare, load_training, nested_oof
from evaluate_predictive_pilot import input_fingerprint, pair_differences
from explicit_feature_selection import flexible_controls, pair_keys
from feature_aggregator import REPLY_KEY
from prepare_full_training import EXPERIMENT, FULL

COMPONENTS = 32


def encode_manifest(path, expected_keys, output, cache_folder, explicit_candidates):
    # Set these before importing the encoder or any HF dependencies.
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    sys.path.insert(0, str(EXPERIMENT.parent / "notebooks/linguistic-features/strategies"))
    from extract_paired_linguistic_strategies import SBERT, SBERT_REVISION, semantic_vectors

    replies = pd.read_parquet(path, columns=[*REPLY_KEY, "reply_text"]).set_index(REPLY_KEY).sort_index()
    if not replies.index.is_unique or len(replies) != len(expected_keys) or not expected_keys.isin(replies.index).all():
        raise ValueError("The training reply manifest differs from the archived pair sides.")
    cache = {
        "dataset_split": "train", "encoder": SBERT, "revision": SBERT_REVISION,
        "manifest_sha256": input_fingerprint(path), "reply_count": len(replies), "components": COMPONENTS,
        "explicit_candidates_sha256": input_fingerprint(explicit_candidates),
        "encoder_pooling": "Existing token-window pooling over the original opening reply",
    }
    vectors_path = output / "reply_embeddings.npy"
    keys_path = output / "reply_embedding_keys.parquet"
    recipe_path = output / "encoder.json"
    if recipe_path.is_file() and vectors_path.is_file() and keys_path.is_file():
        archived = json.loads(recipe_path.read_text())
        if (any(archived.get(key) != value for key, value in cache.items())
                or archived["vectors_sha256"] != input_fingerprint(vectors_path)):
            raise ValueError("The archived embedding recipe differs from this training manifest.")
        pd.testing.assert_index_equal(pd.read_parquet(keys_path).set_index(REPLY_KEY).index, replies.index)
        vectors = np.load(vectors_path, allow_pickle=False)
    else:
        torch.set_num_threads(4)
        print(f"Encoding {len(replies):,} archived training replies with local {SBERT}.", flush=True)
        vectors, chunks = semantic_vectors(replies.rename(columns={"reply_text": "opening_text"}), cache_folder)
        if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
            raise ValueError("Every training reply must have a finite nonzero embedding.")
        with TemporaryDirectory(dir=output) as stage_dir:
            stage = Path(stage_dir)
            np.save(stage / vectors_path.name, vectors, allow_pickle=False)
            replies.index.to_frame(index=False).to_parquet(stage / keys_path.name, index=False)
            cache.update(chunks=chunks, embedding_width=vectors.shape[1],
                         vectors_sha256=input_fingerprint(stage / vectors_path.name))
            (stage / recipe_path.name).write_text(json.dumps(cache, indent=2) + "\n")
            for target in (vectors_path, keys_path, recipe_path):
                (stage / target.name).replace(target)
    if len(vectors) != len(replies) or not np.isfinite(vectors).all():
        raise ValueError("The cached reply matrix is incomplete.")
    return pd.DataFrame(vectors, index=replies.index)


def evaluate(run, baseline, output, cache_folder):
    explicit = run / "predictive/final_explicit"
    candidates = explicit / "explicit_candidates.json"
    if not candidates.is_file():
        raise ValueError("Finalize the explicit candidates before running the latent benchmark.")
    recipe = load_yaml(CONFIG)
    model = load_yaml(CONFIG.parent / recipe["model_selection_config"])
    controls = load_yaml(CONFIG.parent / recipe["flexible_controls_config"])
    model = {**model, "solver": controls["solver"], "symmetric_pairs": True}
    assignments, archive, bases, _ = load_training(run, baseline, model)
    replies, _ = reply_linguistics(assignments, archive, baseline)
    base = {name: bases[name] for name in BASELINES}
    output.mkdir(parents=True, exist_ok=True)
    vectors = encode_manifest(run / "prepared/extraction_inputs.parquet", pair_keys(assignments), output,
                              cache_folder, candidates)
    col_names = [f"minilm_pc_{i + 1}" for i in range(COMPONENTS)]
    components = []

    def build(train, test, outer, inner):
        training_keys, test_keys = pair_keys(train), pair_keys(test)
        if not training_keys.intersection(test_keys).empty:
            raise ValueError("A latent reply crossed the training and scoring partitions.")
        keys = training_keys.append(test_keys)
        pca = PCA(n_components=COMPONENTS, svd_solver="randomized", random_state=model["seed"])
        pca.fit(vectors.loc[training_keys].to_numpy())
        components.append({
            "outer_fold": outer, "inner_fold": inner, "training_replies": len(training_keys),
            "explained_variance": float(pca.explained_variance_ratio_.sum()),
        })
        coordinates = pd.DataFrame(pca.transform(vectors.loc[keys].to_numpy()), index=keys, columns=col_names)
        deltas = pair_differences(pd.concat([train, test]), coordinates)
        designs = flexible_controls(train, test, base, replies, controls)
        return {**designs, **{f"{name}_minilm": design.join(deltas) for name, design in designs.items()}}

    comparisons = [(f"{name}_minilm", name, "latent_increment") for name in BASELINES]
    model_names = [*BASELINES, *(name for name, _, _ in comparisons)]
    print("Fitting grouped nested models with fold-local MiniLM PCA.", flush=True)
    with threadpool_limits(limits=1):
        scores, inner, tuning, folds = nested_oof(
            assignments, dict.fromkeys(model_names), model, "all_training", partition_designs=build,
        )
        metrics, differences, predictions = compare(assignments, scores, comparisons, cohort="all_training",
                                                    method="nested_tuned")
    baseline_oof = pd.read_parquet(explicit / "oof_predictions.parquet")
    baseline_oof = baseline_oof.loc[baseline_oof["cohort"].eq("full_fallback")]
    for name in BASELINES:
        expected = baseline_oof.loc[baseline_oof["model"].eq(f"{name}__baseline__none_0")].set_index("pair_id")
        np.testing.assert_allclose(scores[name], expected.loc[scores.index, "oof_probability_a_wins"],
                                   atol=1e-12, rtol=0)
    tables = {
        "performance": pd.DataFrame(metrics), "paired_intervals": pd.DataFrame(differences),
        "oof_predictions": predictions, "tuning": tuning, "inner_scores": inner,
        "grouped_inner_splits": folds, "pca_diagnostics": pd.DataFrame(components),
    }
    for name, frame in tables.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    lines = [
        "# Offline MiniLM latent baseline", "",
        f"All {len(assignments):,} training pairs use the archived discussion folds and pair orientations. "
        f"MiniLM uses its cached pinned revision. A {COMPONENTS}-component PCA is fitted to unique training "
        "reply embeddings within each partition, then converted to signed A-minus-B pair differences. "
        "The full-cohort flexible explicit baselines reproduced to within 1e-12. "
        "Both penalty and C are selected using mean grouped inner-validation log loss.", "",
        "| Model | ROC-AUC | Pair accuracy | Log loss | Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    metric_order = ["roc_auc", "pair_accuracy", "log_loss", "brier"]
    for name, row in tables["performance"].pivot(index="model", columns="metric", values="estimate").iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{row[key]:.5f}" for key in metric_order) + " |")
    lines.extend([
        "", "| Candidate | Reference | Metric | Difference | 95% paired discussion interval |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for row in tables["paired_intervals"].itertuples():
        lines.append(f"| {row.model} | {row.reference} | {row.metric} | {row.difference:+.5f} | "
                     f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}] |")
    lines.extend(["", "The prior [explicit experiment](../final_explicit/final_explicit_report.md) "
                       "remains archived with its own comparison cohorts.", ""])
    (output / "latent_minilm_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=FULL)
    parser.add_argument("--baseline", type=Path, default=P6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-folder", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.baseline, args.output or args.run / "predictive/latent_minilm", args.cache_folder)
