"""Do the step-3 controls work? Run before trusting any comparison.

Sample: comments over 100 words with embeddings, in posts with >= 2 such comments (the same rows for every variant).

1. Confound probes on the embeddings, per layer x variant, 5-fold CV grouped by post. Target = log words / log hours /
   depth, transformed like X (raw, or within-post centered). Out-of-fold R^2:
     linear     RidgeCV on all dims (for within_resid ~0 by construction: an implementation check)
     nonlinear  gradient boosting on the top 50 PCs (the real check: what length / time info survives nonlinearly)
2. Feature-only delta baselines per variant (L2 logistic, balanced): pooled ROC-AUC and within-post AUC
   (pairs of comments in the same post), with 95% post-clustered bootstrap CIs.

Outputs: results/control_checks_confounds.csv, results/control_checks_delta_features.csv

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/check_controls.py [--layers 4 16 28]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interpretable-features"))
sys.path.insert(0, str(HERE))
from build_features import OUT_DIR  # noqa: E402
from controls import CONFOUND_FEATURES, VARIANTS, Controls, center, within_post_auc  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402
from train_logreg import FEATS  # noqa: E402

RESULTS = HERE / "results"
ALPHAS = np.logspace(-1, 5, 13)


def load_sample(tag: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Library rows aligned to the embedding index, restricted to posts with >= 2 comments; returns (df, emb rows)."""
    idx = pd.read_parquet(EMB_ROOT / tag / "index.parquet")
    df = idx.merge(pd.read_parquet(OUT_DIR / "library.parquet"), on="comment_id", validate="1:1")
    keep = df.groupby("post_id")["comment_id"].transform("size") >= 2
    df = df[keep].reset_index(drop=True)
    return df, df["row"].to_numpy()


def library_features(df: pd.DataFrame) -> list[str]:
    reg = pd.read_csv(OUT_DIR / "library_registry.csv")
    return [f for f in reg["name"] if f in df.columns and df[f].std() > 0 and f != "has_header"]


def winsorize(X: pd.DataFrame) -> np.ndarray:
    return X.clip(X.quantile(0.01), X.quantile(0.99), axis=1).to_numpy(float)


def folds(df: pd.DataFrame):
    return list(GroupKFold(5).split(df, groups=df["post_id"]))


def bootstrap(y, s, posts, n_boot=500, seed=0) -> dict[str, float]:
    """Pooled and within-post AUC with post-clustered percentile CIs."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(posts)
    rows_of = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_list()
    pooled, within = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        r = np.concatenate([rows_of[p] for p in pick])
        # relabel posts so a post drawn twice counts as two posts
        rp = np.concatenate([np.full(len(rows_of[p]), k) for k, p in enumerate(pick)])
        pooled.append(roc_auc_score(y[r], s[r]))
        within.append(within_post_auc(y[r], s[r], rp))
    return {"auc": roc_auc_score(y, s), "auc_lo": np.percentile(pooled, 2.5), "auc_hi": np.percentile(pooled, 97.5),
            "within_auc": within_post_auc(y, s, posts), "within_lo": np.percentile(within, 2.5),
            "within_hi": np.percentile(within, 97.5)}


def confound_probes(df, rows, ctl, cv, tag, layers) -> pd.DataFrame:
    targets = {"log_words": np.log1p(df["n_words"].to_numpy(float)),
               "log_hours": np.log1p(df["hours_since_post"].to_numpy(float)),
               "depth": np.clip(df["depth"].to_numpy(float), 0, 5)}
    out = []
    for L in layers:
        E = np.load(EMB_ROOT / tag / f"layer_{L:02d}.npy")[rows].astype(np.float64)
        for v in VARIANTS:
            t0 = time.time()
            ys = {k: (y if v == "raw" else center(y[:, None], ctl.codes, ctl.n_posts)[:, 0]) for k, y in targets.items()}
            pred = {(k, m): np.zeros(len(df)) for k in ys for m in ("linear", "nonlinear")}
            for tr, te in cv:
                X = ctl.apply(E, v, tr)
                sc = StandardScaler().fit(X[tr])
                Xs = sc.transform(X)
                pcs = PCA(50, random_state=0).fit(Xs[tr]).transform(Xs)
                for k, y in ys.items():
                    pred[(k, "linear")][te] = RidgeCV(alphas=ALPHAS).fit(Xs[tr], y[tr]).predict(Xs[te])
                    pred[(k, "nonlinear")][te] = HistGradientBoostingRegressor(
                        max_iter=300, learning_rate=0.05, random_state=0).fit(pcs[tr], y[tr]).predict(pcs[te])
            row = {"layer": L, "variant": v}
            for (k, m), p in pred.items():
                row[f"r2_{k}_{m}"] = r2_score(ys[k], p)
            out.append(row)
            print(f"  layer {L:2d} {v:12s} " + "  ".join(f"{k}:{m[:3]} {row[f'r2_{k}_{m}']:+.3f}"
                                                         for k, m in pred) + f"  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(out)


def feature_baselines(df, ctl, cv) -> pd.DataFrame:
    y = df["got_delta_op"].astype(int).to_numpy()
    lib = library_features(df)
    sets = {"logreg20": FEATS, "logreg20_no_time": [f for f in FEATS if f != "log_hours_since_post"],
            "length_only": ["log_n_words"], "library": lib}
    out = []
    for name, cols in sets.items():
        for v in VARIANTS:
            use = [c for c in cols if v != "within_resid" or c not in CONFOUND_FEATURES]
            if not use:
                continue
            Xw = winsorize(df[use])
            s = np.zeros(len(df))
            for tr, te in cv:
                X = ctl.apply(Xw, v, tr)
                sc = StandardScaler().fit(X[tr])
                m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
                s[te] = m.decision_function(sc.transform(X[te]))
            r = {"features": name, "variant": v, "n_features": len(use), **bootstrap(y, s, df["post_id"].to_numpy())}
            out.append(r)
            print(f"  {name:17s} {v:12s} k={len(use):2d}  AUC {r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]"
                  f"  within-post {r['within_auc']:.3f} [{r['within_lo']:.3f}, {r['within_hi']:.3f}]", flush=True)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: all extracted layers")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    df, rows = load_sample(args.tag)
    ctl = Controls.from_frame(df)
    cv = folds(df)
    layers = args.layers or json.loads((EMB_ROOT / args.tag / "run.json").read_text())["layers"]
    print(f"{len(df):,} comments in {ctl.n_posts:,} posts (>= 2 per post); delta rate {df['got_delta_op'].mean():.3f}; "
          f"basis: {', '.join(ctl.basis_names)}", flush=True)

    print("\nfeature-only delta baselines:", flush=True)
    feature_baselines(df, ctl, cv).to_csv(RESULTS / "control_checks_delta_features.csv", index=False)
    print("\nconfound probes on embeddings (out-of-fold R^2):", flush=True)
    confound_probes(df, rows, ctl, cv, args.tag, layers).to_csv(RESULTS / "control_checks_confounds.csv", index=False)


if __name__ == "__main__":
    main()
