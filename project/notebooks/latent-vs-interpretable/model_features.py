"""Model-based interpretable features (step 1 of plan.md), small frozen classifiers on MPS.

Each comment (quotes and delta marks removed, as everywhere else) is split at sentence boundaries into chunks of
at most --chunk-words words; every model scores every chunk (truncated at 512 tokens) and the comment's score is
the word-weighted mean over its chunks. Default subset: comments with more than 100 words.

Extractors (one output file each, so they can be run / rerun separately):
    politeness  Intel/polite-guard (same model as the teammates' politeness experiment):
                polite_score = E[label] with impolite=0, neutral=1, somewhat polite=2, polite=3; p_impolite
    toxicity    unitary/toxic-bert (multi-label, sigmoid): tox_toxic, tox_insult, tox_obscene, tox_identity_attack
    rhetoric    zero-shot NLI (MoritzLaurer/deberta-v3-base-zeroshot-v2.0), each appeal scored independently:
                rhet_ethos, rhet_pathos, rhet_logos = P(entailment) of the hypotheses in RHETORIC_HYPOTHESES
                (noisy: a zero-shot proxy, not a trained classifier)

Output: project/data/processed/cmv-features/matched-5/model_<extractor>.parquet (comment_id + columns).

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/model_features.py --limit 200   # timing test
    .venv/bin/python project/notebooks/latent-vs-interpretable/model_features.py               # all extractors
    .venv/bin/python project/notebooks/latent-vs-interpretable/model_features.py --only politeness
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_features import FEATURES_PATH, OUT_DIR, load_text
from features import WORD_RE, clean_comment
from lexical import _prose, sentences

POLITE = ("Intel/polite-guard", "2294eaff6b7ba7c238148b6bcea548d9b63ab4df")
POLITENESS_WEIGHTS = {"impolite": 0, "neutral": 1, "somewhat polite": 2, "polite": 3}
TOXIC = "unitary/toxic-bert"
TOXIC_LABELS = {"toxic": "tox_toxic", "insult": "tox_insult", "obscene": "tox_obscene",
                "identity_hate": "tox_identity_attack"}
NLI = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
RHETORIC_HYPOTHESES = {
    "rhet_ethos": "This argument appeals to the credibility, expertise or experience of the writer or a source.",
    "rhet_pathos": "This argument appeals to emotions.",
    "rhet_logos": "This argument uses logical reasoning or evidence.",
}
EXTRACTORS = ["politeness", "toxicity", "rhetoric"]


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def chunk(body: str | None, max_words: int) -> list[tuple[str, int]]:
    """Sentence-aligned chunks of <= max_words words (a longer sentence is its own chunk): [(text, n_words)]."""
    out, cur, n = [], [], 0
    for s in sentences(_prose(clean_comment(body))):
        k = len(WORD_RE.findall(s))
        if cur and n + k > max_words:
            out.append((" ".join(cur), n))
            cur, n = [], 0
        cur.append(s)
        n += k
    if cur:
        out.append((" ".join(cur), n))
    return out


class Scorer:
    def __init__(self, name: str, revision: str | None = None, batch_size: int = 32):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        kw = {"revision": revision} if revision else {}
        self.tok = AutoTokenizer.from_pretrained(name, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, **kw).eval().to(device())
        self.labels = [self.model.config.id2label[i].strip().lower() for i in range(self.model.config.num_labels)]
        self.bs = batch_size

    @torch.inference_mode()
    def logits(self, texts: list[str], pairs: list[str] | None = None) -> np.ndarray:
        """Logits for each text (or text/hypothesis pair), batched in length order."""
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        for i in range(0, len(order), self.bs):
            idx = order[i:i + self.bs]
            a = [texts[j] for j in idx]
            b = [pairs[j] for j in idx] if pairs is not None else None
            enc = self.tok(a, b, truncation="only_first" if b else True, max_length=512, padding=True,
                           return_tensors="pt").to(device())
            out[idx] = self.model(**enc).logits.float().cpu().numpy()
        return out


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def chunk_scores(extractor: str, texts: list[str], batch_size: int) -> pd.DataFrame:
    if extractor == "politeness":
        s = Scorer(*POLITE, batch_size=batch_size)
        p = softmax(s.logits(texts))
        w = np.array([POLITENESS_WEIGHTS[label] for label in s.labels], dtype=np.float32)
        return pd.DataFrame({"polite_score": p @ w, "p_impolite": p[:, s.labels.index("impolite")]})
    if extractor == "toxicity":
        s = Scorer(TOXIC, batch_size=batch_size)
        p = 1 / (1 + np.exp(-s.logits(texts)))
        return pd.DataFrame({col: p[:, s.labels.index(lab)] for lab, col in TOXIC_LABELS.items()})
    if extractor == "rhetoric":
        s = Scorer(NLI, batch_size=batch_size)
        ent = s.labels.index("entailment")
        return pd.DataFrame({col: softmax(s.logits(texts, [hyp] * len(texts)))[:, ent]
                             for col, hyp in RHETORIC_HYPOTHESES.items()})
    raise ValueError(extractor)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=EXTRACTORS, action="append", help="run just these extractors")
    ap.add_argument("--min-words", type=int, default=100, help="keep comments with MORE words than this")
    ap.add_argument("--chunk-words", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N comments only (timing test, *_smoke files)")
    args = ap.parse_args()

    base = pd.read_parquet(FEATURES_PATH, columns=["comment_id", "n_words"])
    ids = base.loc[base["n_words"] > args.min_words, "comment_id"].tolist()
    if args.limit:
        ids = ids[:args.limit]
    bodies = load_text(ids)
    rows = [(cid, text, n) for cid in ids for text, n in chunk(bodies.get(cid), args.chunk_words)]
    chunks = pd.DataFrame(rows, columns=["comment_id", "text", "n_words"])
    print(f"{len(ids):,} comments -> {len(chunks):,} chunks on {device()}", flush=True)

    for ex in args.only or EXTRACTORS:
        t0 = time.time()
        sc = chunk_scores(ex, chunks["text"].tolist(), args.batch_size)
        dt = time.time() - t0
        w = chunks["n_words"].to_numpy(dtype=float)
        agg = (sc.mul(w, axis=0).groupby(chunks["comment_id"].to_numpy()).sum()
               .div(pd.Series(w).groupby(chunks["comment_id"].to_numpy()).sum(), axis=0))
        agg = agg.reindex(ids).rename_axis("comment_id").reset_index()
        path = OUT_DIR / f"model_{ex}{'_smoke' if args.limit else ''}.parquet"
        agg.to_parquet(path, index=False)
        print(f"[{ex}] {dt:.0f}s ({len(chunks) / dt:.1f} chunks/s) -> {path.name}", flush=True)
        print(agg.drop(columns="comment_id").describe().T[["mean", "std", "min", "max"]].round(3), flush=True)


if __name__ == "__main__":
    main()
