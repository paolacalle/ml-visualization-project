"""Data for the connections report (figures/connections_report.html): how the LLM's latent directions relate to the
interpretable features, for the frozen model (all comments) and frozen vs. fine-tuned (fold 0's held-out comments).

For each configuration (representation x layer x control variant):
  directions  top 10 principal components of the standardized, controlled layer: variance share, delta AUC (each PC is
              oriented so its high end gets more deltas), R^2 from all features (out-of-fold ridge), and the correlation
              of every feature with it
  delta       the LLM's out-of-fold delta score (ridge, as in step 4c): its AUC, correlation of every feature with it
              and with the actual delta label, and the out-of-fold R^2 of the score from each concept family (FAMILY) alone and
              from all features

Representations: frozen_all (frozen, 16,696 comments, 5-fold CV), frozen_f0 and ft_f0 (frozen / fine-tuned on fold 0's
3,340 held-out comments, inner 5-fold CV). Layers 20 and 28; variants raw and within_resid.

Output: results/connections.json

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/connect_features.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_features import OUT_DIR  # noqa: E402
from check_controls import RESULTS, folds, library_features, load_sample, winsorize  # noqa: E402
from compare_delta import ridge_scores  # noqa: E402
from controls import CONFOUND_FEATURES, Controls  # noqa: E402
from explain_embedding import oof_multi  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402

TAG, FOLD, LAYERS, VARIANTS, N_PCS = "qwen2.5-1.5b", 0, (20, 28), ("raw", "within_resid"), 10
# Plain-language concept families (registry group -> family), used for the report and the per-family R^2.
FAMILY = {"length": "Length & timing", "time": "Length & timing",
          "style": "Layout & style", "formatting": "Layout & style",
          "evidence": "Evidence & quoting", "source": "Evidence & quoting", "quoting": "Evidence & quoting",
          "analogy": "Evidence & quoting",
          "hedging": "Stance & hedging", "stance": "Stance & hedging",
          "interaction": "Questions & addressing the reader",
          "rhetoric": "Argument & rhetoric", "fallacy": "Argument & rhetoric", "moral": "Moral language",
          "sentiment": "Sentiment", "tone": "Tone & toxicity", "toxicity": "Tone & toxicity", "politeness": "Politeness"}


def zcorr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlations between the columns of A and of B: [A cols, B cols]."""
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return A.T @ B / len(A)


def analyse(df, E_raw, y, cv, feats_all, groups_of, v) -> dict:
    ctl = Controls.from_frame(df)
    feats = [f for f in feats_all if v != "within_resid" or f not in CONFOUND_FEATURES]
    F_w = winsorize(df[feats])
    F = ctl.apply(F_w, v)
    yv = ctl.apply(y[:, None].astype(float), v)[:, 0]

    # Latent directions (no labels used to fit them).
    E = StandardScaler().fit_transform(ctl.apply(E_raw, v))
    pca = PCA(N_PCS, random_state=0).fit(E)
    P = pca.transform(E)
    aucs = np.array([roc_auc_score(y, P[:, k]) for k in range(N_PCS)])
    P = P * np.where(aucs < 0.5, -1, 1)
    r2_pcs = r2_score(P, oof_multi(F, P, cv), multioutput="raw_values")
    C = zcorr(F, P)

    # The LLM's delta score, out of fold, with controls fitted on train rows.
    s = np.zeros(len(y))
    for tr, te in cv:
        s[te] = ridge_scores(ctl.apply(E_raw, v, tr), y, tr, te)
    fam_r2 = {}
    for fam, members in groups_of(feats).items():
        Fi = F[:, [feats.index(f) for f in members]]
        fam_r2[fam] = float(r2_score(s, oof_multi(Fi, s[:, None], cv)[:, 0]))
    return {
        "features": feats,
        "directions": [{"pc": k + 1, "var_share": float(pca.explained_variance_ratio_[k]), "delta_auc": float(max(aucs[k], 1 - aucs[k])),
                        "r2_from_features": float(r2_pcs[k]), "corr": C[:, k].round(4).tolist()} for k in range(N_PCS)],
        "delta": {"auc": float(roc_auc_score(y, s)),
                  "r2_all": float(r2_score(s, oof_multi(F, s[:, None], cv)[:, 0])),
                  "r2_family": fam_r2,
                  "corr_score": zcorr(F, s[:, None])[:, 0].round(4).tolist(),
                  "corr_label": zcorr(F, yv[:, None])[:, 0].round(4).tolist()},
    }


def main() -> None:
    reg = pd.read_csv(OUT_DIR / "library_registry.csv").set_index("name")
    full, rows = load_sample(TAG)
    feats_all = library_features(full)

    def groups_of(feats):
        out = {}
        for f in feats:
            out.setdefault(FAMILY[reg.loc[f, "group"]], []).append(f)
        return out

    ft_dir = EMB_ROOT / f"{TAG}-ft" / f"fold{FOLD}"
    ft_idx = pd.read_parquet(ft_dir / "index.parquet")
    pos = {c: i for i, c in enumerate(full["comment_id"])}
    sub = np.array([pos[c] for c in ft_idx["comment_id"]])
    f0 = full.iloc[sub].reset_index(drop=True)
    assert (f0["got_delta_op"].astype(int).to_numpy() == ft_idx["label"].to_numpy()).all()

    sets = {
        "frozen_all": (full, lambda L: np.load(EMB_ROOT / TAG / f"layer_{L:02d}.npy")[rows], folds(full)),
        "frozen_f0": (f0, lambda L: np.load(EMB_ROOT / TAG / f"layer_{L:02d}.npy")[rows[sub]],
                      list(GroupKFold(5).split(f0, groups=f0["post_id"]))),
        "ft_f0": (f0, lambda L: np.load(ft_dir / f"layer_{L:02d}.npy"), list(GroupKFold(5).split(f0, groups=f0["post_id"]))),
    }
    out = {"configs": {}, "n": {"frozen_all": len(full), "f0": len(f0)}}
    for name, (df, load, cv) in sets.items():
        y = df["got_delta_op"].astype(int).to_numpy()
        for L in LAYERS:
            E_raw = load(L).astype(np.float64)
            for v in VARIANTS:
                t0 = time.time()
                r = analyse(df, E_raw, y, cv, feats_all, groups_of, v)
                out["configs"][f"{name}|{L}|{v}"] = r
                d = r["delta"]
                print(f"{name:10s} L{L} {v:12s} delta AUC {d['auc']:.3f}; features explain {d['r2_all']:.1%} of the score; "
                      f"PC delta AUCs {', '.join(f'{x['delta_auc']:.3f}' for x in r['directions'][:4])}  ({time.time() - t0:.0f}s)",
                      flush=True)
    (RESULTS / "connections.json").write_text(json.dumps(out))
    print(f"wrote {RESULTS / 'connections.json'}")


if __name__ == "__main__":
    main()
