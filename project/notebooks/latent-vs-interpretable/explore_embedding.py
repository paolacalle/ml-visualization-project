"""Step 4d of plan.md: unsupervised view of the controlled embedding, clusters, and comments to read.

Layer 20 (best in 4c), same sample and controls as step 3. Uses the 4b per-comment scores
(analysis/delta_scores_L<layer>.parquet; run explain_embedding.py first).
    * PCA (50, as in 4b) of the standardized embedding, for raw and within_resid; UMAP of those PCs
    * length check: can within-post length be predicted from the 2-D UMAP position (boosting, CV by post)?
    * k-means clusters (k=8) on the within_resid PCs: size, delta rate (95% post-bootstrap CI), mean unexplained
      score, the features most above / below average (z of within_resid features), 3 comments near the centroid
    * comments to read (120-400 words, random among the extremes so they are typical rather than freak outliers):
        - both ends (top / bottom 2%) of the 6 within_resid PCs with the most delta signal
        - the unexplained delta score: top / bottom 3% split by actual delta

Outputs: results/cluster_table_L<layer>.csv, results/umap_length_check.csv, and (with comment text, so kept out of
git) project/data/processed/cmv-embeddings/<tag>/analysis/explore_L<layer>.json for the report.

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/explore_embedding.py [--layer 20]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_controls import RESULTS, folds, library_features, load_sample, winsorize  # noqa: E402
from build_features import load_text  # noqa: E402
from controls import CONFOUND_FEATURES, Controls, center  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402
from features import clean_comment  # noqa: E402

COLOR_FEATURES = ["question_rate", "you_rate", "i_rate", "hedge_rate", "negation_rate", "has_quote", "courtesy_rate",
                  "vader_sent_mean", "avg_word_len", "number_rate", "has_source", "rhet_logos", "rhet_pathos"]


def pct(x: np.ndarray) -> np.ndarray:
    """Percentile rank 0..99 (ints, compact for the report)."""
    return np.minimum((pd.Series(x).rank(pct=True, method="average").to_numpy() * 100).astype(int), 99)


def post_bootstrap_rate(y, posts, rows, n_boot=500, seed=0):
    """95% CI of the mean of y over `rows`, resampling posts."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"y": y[rows], "p": posts[rows]}).groupby("p")["y"].agg(["sum", "size"])
    s, n = d["sum"].to_numpy(), d["size"].to_numpy()
    b = [(s[i].sum() / n[i].sum()) for i in (rng.integers(0, len(d), len(d)) for _ in range(n_boot))]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n-examples", type=int, default=6)
    args = ap.parse_args()
    import umap

    rng = np.random.default_rng(0)
    df, rows = load_sample(args.tag)
    ctl, cv = Controls.from_frame(df), folds(df)
    y = df["got_delta_op"].astype(int).to_numpy()
    posts = df["post_id"].to_numpy()
    feats = [f for f in library_features(df) if f not in CONFOUND_FEATURES]
    E_raw = np.load(EMB_ROOT / args.tag / f"layer_{args.layer:02d}.npy")[rows].astype(np.float64)
    adir = EMB_ROOT / args.tag / "analysis"
    sc = pd.read_parquet(adir / f"delta_scores_L{args.layer}.parquet")
    sc = sc[sc.variant == "within_resid"].set_index("comment_id").loc[df["comment_id"]]
    unexpl, expl = sc["unexplained"].to_numpy(), sc["explained"].to_numpy()
    pc_table = pd.read_csv(RESULTS / f"pc_table_L{args.layer}.csv")
    log_len_c = center(np.log1p(df[["n_words"]].to_numpy(float)), ctl.codes, ctl.n_posts)[:, 0]

    # PCs and UMAP per variant
    P, U, length_check = {}, {}, []
    for v in ["raw", "within_resid"]:
        t0 = time.time()
        Z = StandardScaler().fit_transform(ctl.apply(E_raw, v))
        P[v] = PCA(50, random_state=0).fit_transform(Z)
        U[v] = umap.UMAP(n_neighbors=30, min_dist=0.15, random_state=0).fit_transform(P[v])
        pred = np.zeros(len(df))
        for tr, te in cv:
            pred[te] = HistGradientBoostingRegressor(random_state=0).fit(U[v][tr], log_len_c[tr]).predict(U[v][te])
        length_check.append({"variant": v, "r2_within_post_length_from_umap": r2_score(log_len_c, pred)})
        print(f"  {v}: UMAP done ({time.time() - t0:.0f}s); within-post length from 2-D position R^2 "
              f"{length_check[-1]['r2_within_post_length_from_umap']:.3f}", flush=True)
    pd.DataFrame(length_check).to_csv(RESULTS / "umap_length_check.csv", index=False)

    # Clusters on the controlled PCs
    Pr = P["within_resid"]
    km = KMeans(args.k, n_init=10, random_state=0).fit(Pr)
    lab = km.labels_
    Fz = StandardScaler().fit_transform(ctl.apply(winsorize(df[feats]), "within_resid"))
    bodies = load_text(df["comment_id"].tolist())
    text = {c: clean_comment(bodies.get(c)) for c in df["comment_id"]}
    readable = df["n_words"].between(120, 400).to_numpy()
    base_rate = y.mean()

    def card(i, **extra):
        cid = df["comment_id"].iat[i]
        return {"comment_id": cid, "post_id": posts[i], "delta": int(y[i]), "n_words": int(df["n_words"].iat[i]),
                "cluster": int(lab[i]), "unexplained_pct": int(pct(unexpl)[i]), "explained_pct": int(pct(expl)[i]),
                "text": text[cid], **extra}

    clusters = []
    for c in range(args.k):
        m = lab == c
        idx = np.where(m)[0]
        lo, hi = post_bootstrap_rate(y, posts, idx)
        prof = Fz[m].mean(0)
        order = np.argsort(prof)
        d = np.linalg.norm(Pr[idx] - km.cluster_centers_[c], axis=1)
        near = [i for i in idx[np.argsort(d)] if readable[i]][:3]
        clusters.append({
            "cluster": c, "n": int(m.sum()), "delta_rate": float(y[m].mean()), "delta_lo": lo, "delta_hi": hi,
            "mean_unexplained_pct": float(pct(unexpl)[m].mean()),
            "high": [[feats[j], round(float(prof[j]), 2)] for j in order[::-1][:4]],
            "low": [[feats[j], round(float(prof[j]), 2)] for j in order[:4]],
            "examples": [card(i) for i in near]})
        print(f"  cluster {c}: n={m.sum():5d} delta {y[m].mean():.3f} [{lo:.3f},{hi:.3f}] (all {base_rate:.3f}); "
              f"high: {', '.join(f for f, _ in clusters[-1]['high'])}; low: {', '.join(f for f, _ in clusters[-1]['low'])}",
              flush=True)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, list) and k != "examples" else v)
                   for k, v in c.items() if k != "examples"} for c in clusters]).to_csv(
        RESULTS / f"cluster_table_L{args.layer}.csv", index=False)

    def sample_ext(score, top: bool, frac: float, mask=None, n=args.n_examples):
        thr = np.quantile(score, 1 - frac if top else frac)
        ok = (score >= thr if top else score <= thr) & readable & (True if mask is None else mask)
        cand = np.where(ok)[0]
        return [int(i) for i in rng.choice(cand, min(n, len(cand)), replace=False)]

    pcs_sel = (pc_table[pc_table.variant == "within_resid"].sort_values("delta_signal", ascending=False).head(6))
    pc_examples = []
    for _, r in pcs_sel.iterrows():
        k = int(r["pc"]) - 1
        s = Pr[:, k]
        pc_examples.append({
            "pc": k + 1, "delta_auc": r["delta_auc"], "r2_from_features": r["r2_from_features"],
            "var_share": r["var_share"], "top_features": r["top_features"],
            "high": [card(i, score=round(float(s[i]), 2)) for i in sample_ext(s, True, 0.02)],
            "low": [card(i, score=round(float(s[i]), 2)) for i in sample_ext(s, False, 0.02)]})
    unexpl_examples = {f"{'high' if top else 'low'}_{'delta' if d else 'nodelta'}":
                       [card(i) for i in sample_ext(unexpl, top, 0.03, mask=(y == d))]
                       for top in (True, False) for d in (1, 0)}

    pts = {"umap_raw": np.round(U["raw"], 2).tolist(), "umap_resid": np.round(U["within_resid"], 2).tolist(),
           "delta": y.tolist(), "cluster": lab.tolist(), "n_words": df["n_words"].astype(int).tolist(),
           "unexplained_pct": pct(unexpl).tolist(), "explained_pct": pct(expl).tolist(),
           "length_vs_post_pct": pct(log_len_c).tolist(),
           "features": {f: pct(df[f].to_numpy(float)).tolist() for f in COLOR_FEATURES},
           "snippet": [text[c][:140].replace("\n", " ") for c in df["comment_id"]]}
    out = {"layer": args.layer, "k": args.k, "base_rate": float(base_rate), "length_check": length_check,
           "clusters": clusters, "pc_examples": pc_examples, "unexplained_examples": unexpl_examples, "points": pts}
    (adir / f"explore_L{args.layer}.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {adir / f'explore_L{args.layer}.json'}")


if __name__ == "__main__":
    main()
