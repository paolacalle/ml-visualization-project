"""Step 4b of plan.md: how much of the embedding do the interpretable features explain, and is the delta signal
in the part they miss?

Per control variant, at one layer (default 20, the best in step 4c); same sample, folds and controls as step 3:
1. Coverage: ridge from the 57 features to every standardized embedding dimension, out-of-fold R^2 per dimension
   (mean = share of the embedding's variation the features explain, each dimension weighted equally); and the same
   for the top --n-pcs principal components of the controlled, standardized embedding.
2. Delta direction: the step-4c embedding delta score s (out-of-fold ridge) is split into
       explained   = g(features), g a ridge fitted on the train rows' inner-CV embedding scores
       unexplained = s - explained
   and each part's delta AUC is reported, with post-bootstrap CIs.
3. PC table (top PCs): variance share, R^2 from features, delta AUC of the PC score, correlation with the
   unexplained score, and the 3 features most correlated with it.

Outputs: results/embedding_coverage.csv, results/delta_split.csv, results/pc_table_L<layer>.csv;
per-comment scores (comment_id, variant, delta_score, explained, unexplained, top PCs) in
project/data/processed/cmv-embeddings/<tag>/analysis/delta_scores_L<layer>.parquet (used by 4d and step 6).

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/explain_embedding.py [--layer 20]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_controls import ALPHAS, RESULTS, folds, library_features, load_sample, winsorize  # noqa: E402
from compare_delta import Bootstrap, ci, inner_oof, ridge_scores  # noqa: E402
from controls import CONFOUND_FEATURES, VARIANTS, Controls  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402


def oof_multi(F, Y, cv) -> np.ndarray:
    """Out-of-fold multi-target ridge predictions of Y from F (F, Y already controlled)."""
    pred = np.zeros_like(Y)
    for tr, te in cv:
        sf = StandardScaler().fit(F[tr])
        m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(sf.transform(F[tr]), Y[tr])
        pred[te] = m.predict(sf.transform(F[te])).reshape(len(te), -1)
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    df, rows = load_sample(args.tag)
    ctl, cv = Controls.from_frame(df), folds(df)
    y = df["got_delta_op"].astype(int).to_numpy()
    groups = df["post_id"].to_numpy()
    feats_all = library_features(df)
    E_raw = np.load(EMB_ROOT / args.tag / f"layer_{args.layer:02d}.npy")[rows].astype(np.float64)
    boot = Bootstrap(y, groups, args.n_boot)
    print(f"{len(df):,} comments; {len(feats_all)} features; layer {args.layer}", flush=True)

    coverage, split, pc_rows, per_comment = [], [], [], []
    for v in VARIANTS:
        t0 = time.time()
        feats = [f for f in feats_all if v != "within_resid" or f not in CONFOUND_FEATURES]
        F_w = winsorize(df[feats])
        # Coverage and PCs use controls fitted on all rows (no labels involved).
        E = StandardScaler().fit_transform(ctl.apply(E_raw, v))
        F = ctl.apply(F_w, v)
        r2_dims = r2_score(E, oof_multi(F, E, cv), multioutput="raw_values")
        pca = PCA(args.n_pcs, random_state=0).fit(E)
        P = pca.transform(E)
        r2_pcs = r2_score(P, oof_multi(F, P, cv), multioutput="raw_values")
        top_k_var = pca.explained_variance_ratio_
        coverage.append({"variant": v, "layer": args.layer, "mean_r2_dims": r2_dims.mean(),
                         "median_r2_dims": np.median(r2_dims), "pcs_var_share": top_k_var.sum(),
                         "r2_pcs_var_weighted": float((r2_pcs * top_k_var).sum() / top_k_var.sum()),
                         "r2_pc1_10": r2_pcs[:10].mean(), "r2_pc11_50": r2_pcs[10:].mean()})

        # Delta direction: out-of-fold embedding score, split into feature-explained and unexplained parts.
        s, expl = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in cv:
            Ec, Fc = ctl.apply(E_raw, v, tr), ctl.apply(F_w, v, tr)
            s[te] = ridge_scores(Ec, y, tr, te)
            s_tr = inner_oof(Ec, y, groups, tr)  # honest scores for the train rows
            sf = StandardScaler().fit(Fc[tr])
            g = RidgeCV(alphas=ALPHAS).fit(sf.transform(Fc[tr]), s_tr)
            expl[te] = g.predict(sf.transform(Fc[te]))
        unexpl = s - expl
        r = {"variant": v, "layer": args.layer, "r2_score_from_features": r2_score(s, expl)}
        for name, sc in [("embedding", s), ("explained", expl), ("unexplained", unexpl)]:
            (p, pb), (w, wb) = boot.stats(sc)
            r.update({f"{name}_auc": p, f"{name}_auc_lo": ci(pb)[0], f"{name}_auc_hi": ci(pb)[1],
                      f"{name}_within": w})
        split.append(r)

        # PC table
        Fz = StandardScaler().fit_transform(F)
        corr = (Fz.T @ StandardScaler().fit_transform(P)) / len(P)  # [features, pcs]
        for k in range(args.n_pcs):
            auc = roc_auc_score(y, P[:, k])
            order = np.argsort(-np.abs(corr[:, k]))[:3]
            pc_rows.append({"variant": v, "pc": k + 1, "var_share": top_k_var[k], "r2_from_features": r2_pcs[k],
                            "delta_auc": auc, "delta_signal": abs(auc - 0.5),
                            "corr_unexplained": np.corrcoef(P[:, k], unexpl)[0, 1],
                            "top_features": "; ".join(f"{feats[i]} ({corr[i, k]:+.2f})" for i in order)})
        per_comment.append(pd.DataFrame({"comment_id": df["comment_id"], "variant": v, "delta_score": s,
                                         "explained": expl, "unexplained": unexpl,
                                         **{f"pc{k + 1}": P[:, k] for k in range(10)}}))
        print(f"  {v:12s} features explain {r2_dims.mean():.1%} of embedding variation (dims), "
              f"{coverage[-1]['r2_pcs_var_weighted']:.1%} of the top {args.n_pcs} PCs | delta AUC: embedding "
              f"{r['embedding_auc']:.3f}, explained part {r['explained_auc']:.3f} "
              f"[{r['explained_auc_lo']:.3f},{r['explained_auc_hi']:.3f}], unexplained part "
              f"{r['unexplained_auc']:.3f} [{r['unexplained_auc_lo']:.3f},{r['unexplained_auc_hi']:.3f}]; "
              f"R^2(score | features) {r['r2_score_from_features']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(coverage).to_csv(RESULTS / "embedding_coverage.csv", index=False)
    pd.DataFrame(split).to_csv(RESULTS / "delta_split.csv", index=False)
    pcs = pd.DataFrame(pc_rows)
    pcs.to_csv(RESULTS / f"pc_table_L{args.layer}.csv", index=False)
    out = EMB_ROOT / args.tag / "analysis"
    out.mkdir(exist_ok=True)
    pd.concat(per_comment).to_parquet(out / f"delta_scores_L{args.layer}.parquet", index=False)

    t = pcs[pcs.variant == "within_resid"].sort_values("delta_signal", ascending=False).head(12)
    print("\nwithin_resid: PCs with the most delta signal\n" + t.drop(columns="variant").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
