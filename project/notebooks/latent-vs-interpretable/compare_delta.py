"""Step 4c of plan.md: delta prediction from features only, embedding only, and both, under each control variant.

Same sample, folds and controls as check_controls.py (16.7k comments over 100 words in posts with >= 2 of them; 5-fold
CV grouped by post; controls fitted on the train fold). Every model is a ridge regression on the 0/1 label with its
penalty chosen by efficient leave-one-out (RidgeCV), on standardized inputs. Only the ranking matters for AUC.
    features   the 57-feature library (or the 20 logreg features); confound features dropped in within_resid
    embedding  one Qwen layer (1,536 dims)
    both       stacking: inner 5-fold out-of-fold scores of the two models above -> logistic regression on the 2
               scores (one ridge on the concatenation would let 1,536 dims drown 57 features under one penalty)

Metrics: pooled ROC-AUC and within-post AUC (pairs in the same post), 95% post-clustered bootstrap CIs; the gains
(both - features, embedding - features) use the same resamples, so their CIs are paired.

Output: results/delta_comparison.csv

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/compare_delta.py [--layers 16] [--features logreg20]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_controls import ALPHAS, RESULTS, folds, library_features, load_sample, winsorize  # noqa: E402
from controls import CONFOUND_FEATURES, VARIANTS, Controls  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402
from train_logreg import FEATS  # noqa: E402


def ridge_scores(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(X[tr])
    return RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))


def inner_oof(X, y, groups, tr) -> np.ndarray:
    """Out-of-fold ridge scores for the train rows (inner 5-fold grouped by post), aligned with tr."""
    s = np.zeros(len(tr))
    for itr, ite in GroupKFold(5).split(tr, groups=groups[tr]):
        s[ite] = ridge_scores(X[tr], y[tr], itr, ite)
    return s


def run_variant(F, E, y, groups, ctl, cv, variant, want_both=True):
    """Out-of-fold scores for features, embedding and both under one control variant."""
    out = {k: np.zeros(len(y)) for k in ("features", "embedding", "both")}
    for tr, te in cv:
        Fc = ctl.apply(F, variant, tr)
        Ec = ctl.apply(E, variant, tr) if E is not None else None
        out["features"][te] = ridge_scores(Fc, y, tr, te)
        if Ec is None:
            continue
        out["embedding"][te] = ridge_scores(Ec, y, tr, te)
        if want_both:
            Z_tr = np.c_[inner_oof(Fc, y, groups, tr), inner_oof(Ec, y, groups, tr)]
            Z_te = np.c_[out["features"][te], out["embedding"][te]]
            sc = StandardScaler().fit(Z_tr)
            out["both"][te] = LogisticRegression().fit(sc.transform(Z_tr), y[tr]).decision_function(sc.transform(Z_te))
    return out


class Bootstrap:
    """Post-clustered bootstrap via draw-count weights: pooled AUC with sample weights, within-post AUC from
    per-post AUCs weighted by (pairs x draws). Same draws for every score, so differences are paired."""

    def __init__(self, y, posts, n_boot=1000, seed=0):
        self.y = y
        self.codes, uniq = pd.factorize(posts)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(uniq), (n_boot, len(uniq)))
        self.post_w = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(float)  # [B, P]
        self.rows_of = pd.Series(np.arange(len(y))).groupby(self.codes).apply(np.array).to_list()
        n1 = np.bincount(self.codes, weights=y, minlength=len(uniq))
        n0 = np.bincount(self.codes, minlength=len(uniq)) - n1
        self.pairs = n1 * n0  # 0 for posts without both classes

    def per_post_auc(self, s):
        a = np.full(len(self.rows_of), np.nan)
        for p, r in enumerate(self.rows_of):
            if self.pairs[p]:
                yy, ss = self.y[r], s[r]
                pos, neg = ss[yy == 1], ss[yy == 0]
                a[p] = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / self.pairs[p]
        return a

    def stats(self, s):
        """(point, boot array) for pooled and within-post AUC."""
        a = np.nan_to_num(self.per_post_auc(s))
        within = float((a * self.pairs).sum() / self.pairs.sum())
        within_b = (self.post_w * a * self.pairs).sum(1) / (self.post_w * self.pairs).sum(1)
        pooled = roc_auc_score(self.y, s)
        pooled_b = np.array([roc_auc_score(self.y, s, sample_weight=w[self.codes]) for w in self.post_w])
        return (pooled, pooled_b), (within, within_b)


def ci(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--features", choices=["library", "logreg20"], default="library")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    df, rows = load_sample(args.tag)
    ctl, cv = Controls.from_frame(df), folds(df)
    y = df["got_delta_op"].astype(int).to_numpy()
    groups = df["post_id"].to_numpy()
    layers = args.layers or json.loads((EMB_ROOT / args.tag / "run.json").read_text())["layers"]
    feat_cols = library_features(df) if args.features == "library" else FEATS
    boot = Bootstrap(y, groups, args.n_boot)
    print(f"{len(df):,} comments, {ctl.n_posts:,} posts; features = {args.features} ({len(feat_cols)}); "
          f"layers {layers}", flush=True)

    out = []
    for v in VARIANTS:
        cols = [c for c in feat_cols if v != "within_resid" or c not in CONFOUND_FEATURES]
        F = winsorize(df[cols])
        feat_stats = None
        for L in layers:
            t0 = time.time()
            E = np.load(EMB_ROOT / args.tag / f"layer_{L:02d}.npy")[rows].astype(np.float64)
            scores = run_variant(F, E, y, groups, ctl, cv, v)
            st = {k: boot.stats(s) for k, s in scores.items()}
            feat_stats = feat_stats or st["features"]  # identical across layers
            st["features"] = feat_stats
            line = f"  {v:12s} L{L:2d}"
            for k in ("features", "embedding", "both"):
                (p, pb), (w, wb) = st[k]
                r = {"variant": v, "layer": L, "model": k, "n_features": len(cols),
                     "auc": p, "auc_lo": ci(pb)[0], "auc_hi": ci(pb)[1],
                     "within_auc": w, "within_lo": ci(wb)[0], "within_hi": ci(wb)[1]}
                if k != "features":
                    (fp, fpb), (fw, fwb) = feat_stats
                    r.update({"gain_auc": p - fp, "gain_lo": ci(pb - fpb)[0], "gain_hi": ci(pb - fpb)[1],
                              "gain_within": w - fw, "gain_within_lo": ci(wb - fwb)[0],
                              "gain_within_hi": ci(wb - fwb)[1]})
                    line += f"  {k} {p:.3f} (gain {p - fp:+.3f} [{ci(pb - fpb)[0]:+.3f},{ci(pb - fpb)[1]:+.3f}])"
                else:
                    line += f"  features {p:.3f} [{ci(pb)[0]:.3f},{ci(pb)[1]:.3f}]"
                out.append(r)
            print(line + f"  ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(out).to_csv(RESULTS / f"delta_comparison_{args.features}.csv", index=False)


if __name__ == "__main__":
    main()
