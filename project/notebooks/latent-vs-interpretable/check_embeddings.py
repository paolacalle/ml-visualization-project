"""Alignment and sanity checks for step-2 embeddings, before any comparison.

1. index rows join 1:1 to library.parquet; text hashes still match the current cleaned text; arrays are finite
2. baseline probes per layer (ridge, 5-fold CV grouped by post): R^2 for log n_words (expected HIGH on raw
   embeddings: step 3 must remove it) and ROC-AUC for got_delta_op (a first look, no controls yet)

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/check_embeddings.py [--tag qwen2.5-1.5b]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interpretable-features"))
sys.path.insert(0, str(HERE))
from build_features import OUT_DIR, load_text  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402
from features import clean_comment  # noqa: E402


def cv_predict(X, y, groups, model, proba=False):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = model().fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--pca", type=int, default=256, help="PCA dims before the probes (speed)")
    args = ap.parse_args()
    d = EMB_ROOT / args.tag
    run = json.loads((d / "run.json").read_text())
    idx = pd.read_parquet(d / "index.parquet")
    lib = pd.read_parquet(OUT_DIR / "library.parquet")
    df = idx.merge(lib, on="comment_id", how="left", validate="1:1")

    assert idx["comment_id"].is_unique and (idx["row"].to_numpy() == np.arange(len(idx))).all()
    assert df["post_id"].notna().all(), "index rows missing from library"
    bodies = load_text(idx["comment_id"].tolist())
    sha = [hashlib.sha1(clean_comment(bodies.get(c)).encode()).hexdigest() for c in idx["comment_id"]]
    n_bad = int((np.array(sha) != idx["text_sha1"].to_numpy()).sum())
    print(f"{len(idx):,} rows join to the library; text hash mismatches: {n_bad}; "
          f"truncated: {idx['truncated'].mean():.1%}; tokens median {idx['n_tokens'].median():.0f}")

    groups = df["post_id"].to_numpy()
    y_len = np.log1p(df["n_words"].to_numpy())
    y_delta = df["got_delta_op"].astype(int).to_numpy()
    rows = []
    for L in run["layers"]:
        X = np.load(d / f"layer_{L:02d}.npy").astype(np.float32)
        assert np.isfinite(X).all() and X.shape[0] == len(idx)
        X = PCA(args.pca, random_state=0).fit_transform(StandardScaler().fit_transform(X))
        r2 = r2_score(y_len, cv_predict(X, y_len, groups, lambda: make_pipeline(StandardScaler(), Ridge(10.0))))
        auc = roc_auc_score(y_delta, cv_predict(X, y_delta, groups, lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced")), proba=True))
        rows.append({"layer": L, "r2_log_n_words": r2, "auc_delta_raw": auc})
        print(f"  layer {L:2d}: R^2(log n_words) {r2:.3f}   AUC(delta, raw) {auc:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results" / f"embedding_checks_{args.tag}.csv", index=False)


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    main()
