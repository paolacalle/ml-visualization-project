"""Prepare existing P6 inputs without labels, using the archived offline feature recipes."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare_heldout_extraction import HELDOUT, PHASE, checked_table, json_file
from evaluate_argument_length_sensitivity import TIMING
from evaluate_predictive_pilot import P6, REPLY_KEY, input_fingerprint, paired

STRATEGY_DIR = paired.DATA / "paired-linguistic-strategies/20261121T203952524644Z"
ZIPF_DIR = paired.DATA / "word-frequency-sensitivity/20261120T200442635948Z"


def preflight():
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
        cached = try_to_load_from_cache(model, "config.json", revision=revision)
        # A short commit pin may only be present as part of a full snapshot-directory name.
        cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        snapshots = cache / ("models--" + model.replace("/", "--")) / "snapshots"
        found = any(path.exists() for path in snapshots.glob(f"{revision}*/config.json"))
        if not isinstance(cached, str) and not found:
            blockers.append(f"Cached {field} model {model} at revision {revision} missing.")
    return {"ready": not blockers, "blockers": blockers, "p6_reference": str(P6), "required_packages": required,
            "label_reads": 0}


def prepare(output):
    status = preflight()
    json_file(output / "p6_preflight.json", status)
    if not status["ready"]:
        print("\n".join(status["blockers"]), flush=True)
        return False

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    notebooks = paired.NOTEBOOKS / "linguistic-features"
    sys.path[:0] = [str(notebooks / name) for name in ("strategies", "lexical-complexity", "links")]
    from analyze_external_links import measure_opening
    from analyze_word_frequency_sensitivity import measure_variants
    from discover_op_topics import BODY_WEIGHT, MODEL, REVISION, embed
    from extract_paired_linguistic_strategies import lexical_features, semantic_vectors, sentiment_scores
    from sentence_transformers import SentenceTransformer
    from text_preprocessing import minimal_text
    import torch

    torch.set_num_threads(4)
    pair_script = paired.import_script("published_pairs", paired.PAIR_SCRIPT)
    builder = paired.import_script("branch_builder", pair_script.BUILDER)
    prepared = output / "prepared"
    original = pd.read_parquet(prepared / "extraction_inputs.parquet").set_index(REPLY_KEY)
    base = pd.read_parquet(prepared / "reply_controls_no_labels.parquet").set_index(REPLY_KEY).loc[original.index]
    body = original["reply_text"]
    clean = body.map(lambda raw: minimal_text("\n".join(builder.opening_text_lines(raw))))
    text = clean.to_frame("opening_text")
    lexical = lexical_features(text)
    sentiment, _ = sentiment_scores(text, None)
    vectors, _ = semantic_vectors(text, None)

    files = {}
    posts = checked_table(
        builder.TEXT, builder.manifest(builder.TEXT), f"posts/split={PHASE}", ["post_id", "title", "body"],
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
    destination = prepared / "reply_p6_no_labels.parquet"
    result.reset_index().to_parquet(destination, index=False)
    json_file(prepared / "reply_p6_manifest.json", {
        "source": "Pinned training P6 feature producers applied to held-out input texts and timestamps",
        "labels_read": False, "sha256": input_fingerprint(destination), "op_body_weight": BODY_WEIGHT,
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
