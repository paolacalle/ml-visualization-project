"""Prepare existing P6 inputs without labels, using the archived offline feature recipes."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare_heldout_extraction import FULL, HELDOUT, PHASE, checked_table, json_file
from audit_argumentative_discovery import reply_linguistics
from evaluate_argument_length_sensitivity import TIMING
from evaluate_full_gemini import load_training
from evaluate_predictive_pilot import P6, REPLY_KEY, input_fingerprint, paired
from config_loader import load_yaml
from evaluate_full_gemini import CONFIG as MODEL_CONFIG

STRATEGY_DIR = paired.DATA / "paired-linguistic-strategies/20261121T203952524644Z"
ZIPF_DIR = paired.DATA / "word-frequency-sensitivity/20261120T200442635948Z"


def preflight(resources=None):
    strategy = json.loads((STRATEGY_DIR / "results.json").read_text())
    zipf = json.loads((ZIPF_DIR / "results.json").read_text())
    required = {**strategy["versions"], "nltk": zipf["nltk_version"], "wordfreq": zipf["wordfreq_version"]}
    blockers = []
    for package, expected in required.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed != expected:
            blockers.append(f"{package} {expected} required; installed {installed or 'missing'}.")
    if not any(reason.startswith("nltk ") for reason in blockers):
        import nltk
        try:
            nltk.data.find(f"taggers/{zipf['pos_resource']}")
        except LookupError:
            blockers.append(f"NLTK resource {zipf['pos_resource']} missing.")
    from huggingface_hub import try_to_load_from_cache
    for field in ("semantic", "sentiment"):
        model = strategy[f"{field}_model"]
        revision = strategy[f"{field}_revision"]
        if field == "sentiment" and resources is not None:
            path = Path(resources["model_snapshot"])
            assets = resources["model_sha256"]
            if (resources["model"] != model or not resources["revision"].startswith(revision)
                    or path.name != resources["revision"] or not assets
                    or any(not (path / file).is_file() or input_fingerprint(path / file) != sha
                           for file, sha in assets.items())):
                blockers.append("The recovered sentiment files differ from the pinned revision manifest.")
            continue
        cached = try_to_load_from_cache(model, "config.json", revision=revision)
        # A short commit pin may only be present as part of a full snapshot-directory name.
        cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        snapshots = cache / ("models--" + model.replace("/", "--")) / "snapshots"
        found = any(path.exists() for path in snapshots.glob(f"{revision}*/config.json"))
        if not isinstance(cached, str) and not found:
            blockers.append(f"Cached {field} model {model} at revision {revision} missing.")
    return {"ready": not blockers, "blockers": blockers, "p6_reference": str(P6), "required_packages": required,
            "label_reads": 0}


def compute(original, base, split, builder, resources):
    notebooks = paired.NOTEBOOKS / "linguistic-features"
    sys.path[:0] = [str(notebooks / name) for name in ("strategies", "lexical-complexity", "links", "topics")]
    from analyze_external_links import measure_opening
    from analyze_word_frequency_sensitivity import measure_variants
    from discover_op_topics import BODY_WEIGHT, MODEL, REVISION, embed
    import extract_paired_linguistic_strategies as strategies
    from sentence_transformers import SentenceTransformer
    from text_preprocessing import minimal_text
    import torch

    torch.set_num_threads(4)
    if resources:
        # Resolve the archived short pin to its exact local snapshot for offline loading.
        strategies.SENTIMENT = resources["model_snapshot"]
        strategies.SENTIMENT_REVISION = resources["revision"]
    body = original["reply_text"]
    clean = body.map(lambda raw: minimal_text("\n".join(builder.opening_text_lines(raw))))
    text = clean.to_frame("opening_text")
    lexical = strategies.lexical_features(text)
    sentiment, _ = strategies.sentiment_scores(text, None)
    vectors, _ = strategies.semantic_vectors(text, None)

    files = {}
    posts = checked_table(
        builder.TEXT, builder.manifest(builder.TEXT), f"posts/split={split}", ["post_id", "title", "body"],
        files, ids=set(original.index.get_level_values("discussion_id")),
    ).set_index("post_id")
    posts["title_clean"] = posts["title"].fillna("").str.replace(
        r"(?i)^\s*(?:\[\s*)?cmv(?:\s*\])?\s*[:\-–—]?\s*", "", regex=True,
    ).map(minimal_text)
    posts["body_clean"] = posts["body"].map(lambda raw: minimal_text("\n".join(builder.opening_text_lines(raw))))
    encoder = SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device="cpu")
    op_vectors, _ = embed(posts, encoder)
    expected = posts.index.get_indexer(original.index.get_level_values("discussion_id"))
    if (expected < 0).any():
        raise ValueError("Missing held-out OP embedding.")
    cosine = np.einsum("ij,ij->i", vectors, op_vectors[expected])
    cosine[(np.linalg.norm(vectors, axis=1) == 0) | (np.linalg.norm(op_vectors[expected], axis=1) == 0)] = np.nan
    names = [name.removeprefix("a_minus_b_") for name in json.loads((P6 / "results.json").read_text())["features"]]
    result = base.assign(
        **{TIMING: np.log1p(base["reply_delay_minutes"])},
        mean_content_word_zipf=body.map(lambda raw: measure_variants(raw)["content_words"]),
        has_external_link=body.map(lambda raw: measure_opening(builder.opening_text_lines(raw))["has_external_link"]),
        net_sentiment=sentiment["net_sentiment"], op_cosine=np.clip(cosine, -1, 1),
    ).join(lexical.filter(like="strategy::"), validate="one_to_one")[names]
    return result, BODY_WEIGHT, files


def replay_training(output, builder, resources):
    """Recompute the original feature recipes on training replies spanning the length distribution."""
    config = load_yaml(MODEL_CONFIG)
    assignments, archive, _, _ = load_training(FULL, P6, config)
    archived, _ = reply_linguistics(assignments, archive, P6)
    frozen = pd.read_parquet(FULL / "prepared/extraction_inputs.parquet").set_index(REPLY_KEY)
    ordered = archived.sort_index().sort_values("word_count", kind="stable")
    indices = np.linspace(0, len(ordered) - 1, 36, dtype=int)
    selected = ordered.iloc[indices].index
    original = frozen.loc[selected]
    meta = builder.manifest(builder.METADATA)
    sources = {}
    comments = checked_table(builder.METADATA, meta, "comments/split=train",
                             ["comment_id", "post_id", "created_utc"], sources,
                             ids=set(original.index.get_level_values("reply_id")))
    posts = checked_table(builder.METADATA, meta, "posts/split=train", ["post_id", "created_utc"], sources,
                          ids=set(original.index.get_level_values("discussion_id")))
    timestamps = comments.rename(columns={"post_id": "discussion_id", "comment_id": "reply_id"}).set_index(REPLY_KEY)
    timestamps["reply_delay_minutes"] = (timestamps["created_utc"] - timestamps.index.get_level_values(
        "discussion_id").map(posts.set_index("post_id")["created_utc"])) / 60
    # Predictor word counts use the same quote/edit exclusion as the original length recipe.
    base = timestamps.loc[selected, ["reply_delay_minutes"]].assign(
        word_count=original["reply_text"].map(builder.opening_word_count),
    )
    regenerated, _, _ = compute(original, base, "train", builder, resources)
    expected = archived.loc[selected, regenerated.columns]
    tolerance = pd.Series(1e-12, index=regenerated.columns)
    # Float32 model outputs can differ in their last bits with different batch shapes.
    tolerance[["net_sentiment", "op_cosine"]] = 5e-6
    difference = (regenerated - expected).abs()
    matches = difference.le(tolerance) | (regenerated.isna() & expected.isna())
    replay_path = output / "p6_training_replay.parquet"
    pd.concat({"archived": expected, "regenerated": regenerated, "absolute_difference": difference},
              axis=1).stack(level=1).rename_axis([*REPLY_KEY, "feature"]).reset_index().to_parquet(
                  replay_path, index=False,
              )
    status = {
        "passed": bool(matches.all().all()), "replies": len(selected), "p6_features": len(regenerated.columns),
        "max_absolute_difference": difference.max().to_dict(), "absolute_tolerance": tolerance.to_dict(),
        "mismatches": matches.eq(False).sum().to_dict(), "replay_sha256": input_fingerprint(replay_path),
        "heldout_outcomes_read": False, "source_metadata_sha256": {str(path): sha for path, sha in sources.items()},
    }
    json_file(output / "p6_reproducibility.json", status)
    return status


def prepare(output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    environment = output / "p6_environment"
    resource_path = environment / "resource_manifest.json"
    resources = json.loads(resource_path.read_text()) if resource_path.is_file() else None
    if resources:
        os.environ["NLTK_DATA"] = str(environment / "nltk_data")
        if input_fingerprint(environment / "nltk_data/taggers/averaged_perceptron_tagger_eng.zip") != (
                resources["pos_resource"]["sha256"]):
            raise ValueError("Recovered tagger files differ from their manifest.")
    status = preflight(resources)
    json_file(output / "p6_preflight.json", status)
    if not status["ready"]:
        print("\n".join(status["blockers"]), flush=True)
        return False
    pair_script = paired.import_script("published_pairs", paired.PAIR_SCRIPT)
    builder = paired.import_script("branch_builder", pair_script.BUILDER)
    replay = replay_training(output, builder, resources)
    if not replay["passed"]:
        print("Archived training P6 feature replay differs. Held-out P6 preparation stopped.", flush=True)
        return False
    print(f"Verified {replay['p6_features']} P6 features on {replay['replies']} archived training replies.", flush=True)
    prepared = output / "prepared"
    original = pd.read_parquet(prepared / "extraction_inputs.parquet").set_index(REPLY_KEY)
    base = pd.read_parquet(prepared / "reply_controls_no_labels.parquet").set_index(REPLY_KEY).loc[original.index]
    result, body_weight, files = compute(original, base, PHASE, builder, resources)
    destination = prepared / "reply_p6_no_labels.parquet"
    result.reset_index().to_parquet(destination, index=False)
    json_file(prepared / "reply_p6_manifest.json", {
        "source": "Pinned training P6 feature producers applied to held-out input texts and timestamps",
        "labels_read": False, "sha256": input_fingerprint(destination), "op_body_weight": body_weight,
        "p6_replay_sha256": input_fingerprint(output / "p6_reproducibility.json"),
        "training_p6_recipe_sha256": input_fingerprint(P6 / "results.json"),
        "complete_replies": int(result.notna().all(axis=1).sum()), "total_replies": len(result),
        "op_source_sha256": {str(path): sha for path, sha in files.items()},
        "dependencies": status["required_packages"],
    })
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        status = preflight()
        json_file(args.run / "p6_preflight.json", status)
        print(json.dumps(status, indent=2))
    else:
        raise SystemExit(0 if prepare(args.run) else 1)
