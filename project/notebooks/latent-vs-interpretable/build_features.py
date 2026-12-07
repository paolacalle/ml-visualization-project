"""Interpretable feature library (step 1 of plan.md): one table comment_id -> features, plus a registry.

Combines
    * the 20 logreg features (interpretable-features/: base features.parquet + fallacy scores), same definitions
      as train_logreg.build_matrix,
    * cheap lexical/structural features and VADER sentiment (lexical.py), computed here for all 41k comments,
    * model-based features (model_features.py outputs, >100-word subset; NaN elsewhere) when they exist.

Raw values: no winsorizing or scaling here (that belongs to each analysis). Confounds (n_words, hours, post_id)
are kept as columns for step 3.

Outputs (project/data/processed/cmv-features/matched-5/):
    library.parquet        comment_id, post_id, split, labels, confounds, every feature
    library_registry.csv   name, group, source, cost, subset, description

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/build_features.py [--limit 500]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interpretable-features"))
sys.path.insert(0, str(HERE))
from extract_features import load_text  # noqa: E402
from lexical import LEXICAL_FEATURES, VADER_FEATURES, extract_lexical, extract_vader  # noqa: E402
from train_logreg import FEATURES_PATH, FEATS, LABELS, build_matrix, load_fallacy_scores  # noqa: E402

OUT_DIR = FEATURES_PATH.parent
SAMPLE_PATH = OUT_DIR.parents[1] / "cmv-fallacy" / "matched-5" / "sample.parquet"
ID_COLS = ["comment_id", "post_id", "split", "got_delta_op", "got_delta_any"]
CONFOUNDS = ["n_words", "hours_since_post", "depth", "score"]

# name -> (group, source, cost, subset, description). Subset "all" = 41k matched-5; ">100w" = the model subset.
REGISTRY: dict[str, tuple[str, str, str, str, str]] = {}


def reg(names, group, source, cost, subset, desc):
    for n in [names] if isinstance(names, str) else names:
        REGISTRY[n] = (group, source, cost, subset, desc(n) if callable(desc) else desc)


LOGREG_GROUP = {"log_n_words": "length", "log_hours_since_post": "time", "has_source": "source",
                "avg_word_len": "style", "avg_sent_len": "style", "number_rate": "evidence", "year_rate": "evidence",
                "hedge_rate": "hedging", "analogy_rate": "analogy"}
for f in FEATS:
    if f.startswith("fallacy_"):
        reg(f, "fallacy", "fallacy-model (DeBERTa-v3, fine-tuned), mean P over windows", "model", "all", LABELS[f])
    elif f.startswith("moral_"):
        reg(f, "moral", "regex lexicon (interpretable-features/features.py)", "cheap", "all", LABELS[f])
    else:
        reg(f, LOGREG_GROUP[f], "regex / metadata (interpretable-features)", "cheap", "all", LABELS[f])

LEX_INFO = {
    "question_rate": ("interaction", "'?' per 100 words"),
    "has_question": ("interaction", "any '?'"),
    "frac_question_sents": ("interaction", "share of sentences ending in '?'"),
    "exclaim_rate": ("tone", "'!' per 100 words"),
    "you_rate": ("interaction", "second person (you, your, you're, u ...) per 100 words"),
    "i_rate": ("stance", "first person singular (I, me, my ...) per 100 words"),
    "we_rate": ("stance", "first person plural (we, us, our ...) per 100 words"),
    "negation_rate": ("stance", "negations (not, no, never, n't, nothing ...) per 100 words"),
    "has_quote": ("quoting", "quotes the OP / parent with '>'"),
    "n_quote_blocks": ("quoting", "number of contiguous '>' blocks"),
    "quote_frac": ("quoting", "share of characters inside '>' lines"),
    "inline_quote_rate": ("quoting", "\"...\" spans per 100 words"),
    "n_paragraphs": ("formatting", "paragraphs (blank-line separated)"),
    "words_per_paragraph": ("formatting", "mean words per paragraph"),
    "has_list": ("formatting", ">= 2 list items (-, *, 1.)"),
    "n_list_items": ("formatting", "list item lines"),
    "has_header": ("formatting", "markdown header (#)"),
    "emphasis_rate": ("formatting", "**bold** / *italic* spans per 100 words"),
    "caps_rate": ("tone", "ALL-CAPS words (3+ letters) per 100 words"),
    "courtesy_rate": ("politeness", "courtesy markers (thanks, sorry, please, good point, you're right ...) per 100 words"),
    "has_courtesy": ("politeness", "any courtesy marker"),
}
for f in LEXICAL_FEATURES:
    reg(f, LEX_INFO[f][0], "regex (lexical.py)", "cheap", "all", LEX_INFO[f][1])
VADER_INFO = {
    "vader_compound": "VADER compound on the whole comment (saturates on long text)",
    "vader_pos": "VADER positive share, whole comment", "vader_neg": "VADER negative share, whole comment",
    "vader_neu": "VADER neutral share, whole comment",
    "vader_sent_mean": "mean per-sentence VADER compound", "vader_sent_sd": "SD of per-sentence VADER compound",
    "vader_frac_pos": "share of sentences with compound >= 0.05",
    "vader_frac_neg": "share of sentences with compound <= -0.05",
}
for f in VADER_FEATURES:
    reg(f, "sentiment", "VADER (vaderSentiment 3.3.2)", "cheap", "all", VADER_INFO[f])

MODEL_INFO = {
    "politeness": ("politeness", "Intel/polite-guard, word-weighted mean over <=200-word chunks. NOISY: out of domain, "
                   "rates plain argumentative prose / disagreement as impolite (mean P(impolite) ~0.8)", {
        "polite_score": "expected politeness 0 (impolite) .. 3 (polite)", "p_impolite": "P(impolite)"}),
    "toxicity": ("toxicity", "unitary/toxic-bert, word-weighted mean over chunks", {
        "tox_toxic": "P(toxic)", "tox_insult": "P(insult)", "tox_obscene": "P(obscene)",
        "tox_identity_attack": "P(identity hate)"}),
    "rhetoric": ("rhetoric", "zero-shot NLI (deberta-v3-base-zeroshot-v2.0), word-weighted mean over chunks. NOISY: "
                 "unvalidated zero-shot proxy", {
        "rhet_ethos": "P(appeals to credibility / expertise)", "rhet_pathos": "P(appeals to emotions)",
        "rhet_logos": "P(uses logical reasoning or evidence)"}),
}
for _ex, (grp, src, cols) in MODEL_INFO.items():
    for c, d in cols.items():
        reg(c, grp, src, "model", ">100w", d)


def compute_lexical(ids: list[str], chunk: int = 10000) -> pd.DataFrame:
    rows = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        bodies = load_text(part)
        rows += [{"comment_id": cid, **extract_lexical(bodies.get(cid)), **extract_vader(bodies.get(cid))}
                 for cid in part]
        print(f"  lexical {min(i + chunk, len(ids)):,}/{len(ids):,}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="first N comments only (writes library_smoke.parquet)")
    args = ap.parse_args()

    base = pd.read_parquet(FEATURES_PATH)
    if args.limit:
        base = base.head(args.limit)
    base = base.merge(load_fallacy_scores(), on="comment_id", how="left")
    meta = pd.read_parquet(SAMPLE_PATH, columns=["comment_id", "depth", "score"])
    df = base[ID_COLS + ["n_words", "hours_since_post"]].merge(meta, on="comment_id", how="left")
    df = pd.concat([df, build_matrix(base).reset_index(drop=True)], axis=1)

    t0 = time.time()
    df = df.merge(compute_lexical(df["comment_id"].tolist()), on="comment_id", how="left")
    print(f"lexical + VADER: {time.time() - t0:.0f}s", flush=True)

    for ex, (_g, _s, cols) in MODEL_INFO.items():
        path = OUT_DIR / f"model_{ex}.parquet"
        if path.exists():
            df = df.merge(pd.read_parquet(path), on="comment_id", how="left")
        else:
            print(f"(no {path.name} yet: run model_features.py --only {ex})")
            for c in cols:
                REGISTRY.pop(c, None)

    feats = [f for f in REGISTRY if f in df.columns]
    df = df[ID_COLS + CONFOUNDS + feats]
    path = OUT_DIR / ("library_smoke.parquet" if args.limit else "library.parquet")
    df.to_parquet(path, index=False)
    registry = pd.DataFrame([(n, *REGISTRY[n]) for n in feats],
                            columns=["name", "group", "source", "cost", "subset", "description"])
    if not args.limit:
        registry.to_csv(OUT_DIR / "library_registry.csv", index=False)
    print(f"wrote {path} {df.shape}; {len(feats)} features in {registry['group'].nunique()} groups")
    big = df[df["n_words"] > 100]
    print(big[feats].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
    print("missing (>100w):", big[feats].isna().sum()[lambda s: s > 0].to_dict())


if __name__ == "__main__":
    main()
