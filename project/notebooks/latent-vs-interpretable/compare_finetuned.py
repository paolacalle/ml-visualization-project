"""Step 5 analysis: fine-tuned vs. frozen representations, within one outer fold's held-out comments.

The fine-tuned model of fold k only embedded fold k's test comments (it never trained on them), so everything here runs
on those comments, with an inner 5-fold CV grouped by post, and the frozen embeddings get exactly the same treatment
on exactly the same comments. Posts are whole within an outer fold, so within-post controls work unchanged.

    delta (4c)   AUC of: features; frozen layer L; fine-tuned layer L; features + each (stacked); and the fine-tuned
                 model's own logit (no probe; under within / within_resid the logit itself is controlled)
    probes (4a)  R^2 of every feature from frozen vs. fine-tuned layer L (multi-target ridge), and the change
    coverage (4b) share of each representation explained by the features; R^2 of its delta score from the features

All with three control variants; delta AUCs with 1,000 post-clustered bootstrap resamples (paired: fine-tuned - frozen).

Outputs: results/ft_fold<k>_delta.csv, results/ft_fold<k>_probes.csv, results/ft_fold<k>_coverage.csv

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/compare_finetuned.py --fold 0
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
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_controls import ALPHAS, RESULTS, library_features, load_sample, winsorize  # noqa: E402
from compare_delta import Bootstrap, ci, inner_oof, ridge_scores  # noqa: E402
from controls import CONFOUND_FEATURES, VARIANTS, Controls  # noqa: E402
from explain_embedding import oof_multi  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402


def stacked(F, E, y, groups, ctl, cv, v):
    """Out-of-fold scores: features, representation, and the two stacked (as in compare_delta.run_variant)."""
    s = {k: np.zeros(len(y)) for k in ("features", "rep", "both")}
    for tr, te in cv:
        Fc, Ec = ctl.apply(F, v, tr), ctl.apply(E, v, tr)
        s["features"][te] = ridge_scores(Fc, y, tr, te)
        s["rep"][te] = ridge_scores(Ec, y, tr, te)
        Z_tr = np.c_[inner_oof(Fc, y, groups, tr), inner_oof(Ec, y, groups, tr)]
        Z_te = np.c_[s["features"][te], s["rep"][te]]
        sc = StandardScaler().fit(Z_tr)
        s["both"][te] = LogisticRegression().fit(sc.transform(Z_tr), y[tr]).decision_function(sc.transform(Z_te))
    return s


def probe_r2(E, T, ctl, cv, v):
    """Out-of-fold R^2 per target column of ridge from E to T, both under control v."""
    pred, T_all = np.zeros_like(T), np.zeros_like(T)
    for tr, te in cv:
        X, Tc = ctl.apply(E, v, tr), ctl.apply(T, v, tr)
        T_all[te] = Tc[te]
        sx, st = StandardScaler().fit(X[tr]), StandardScaler().fit(Tc[tr])
        m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(sx.transform(X[tr]), st.transform(Tc[tr]))
        pred[te] = st.inverse_transform(m.predict(sx.transform(X[te])))
    return r2_score(T_all, pred, multioutput="raw_values")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    ft_dir = EMB_ROOT / f"{args.tag}-ft" / f"fold{args.fold}"
    run = json.loads((ft_dir / "run.json").read_text())
    layers = args.layers or run["layers"]
    ft_idx = pd.read_parquet(ft_dir / "index.parquet")

    full, frozen_rows = load_sample(args.tag)
    pos = {c: i for i, c in enumerate(full["comment_id"])}
    sub = np.array([pos[c] for c in ft_idx["comment_id"]])
    df = full.iloc[sub].reset_index(drop=True)
    frozen_rows = frozen_rows[sub]
    assert (df["got_delta_op"].astype(int).to_numpy() == ft_idx["label"].to_numpy()).all()

    y = df["got_delta_op"].astype(int).to_numpy()
    groups = df["post_id"].to_numpy()
    ctl = Controls.from_frame(df)
    cv = list(GroupKFold(5).split(df, groups=groups))
    boot = Bootstrap(y, groups, args.n_boot)
    feats_all = library_features(full)
    print(f"fold {args.fold}: {len(df):,} held-out comments in {ctl.n_posts:,} posts; layers {layers}; "
          f"fine-tuned raw test AUC {run['test_auc_raw']:.3f}", flush=True)

    def stat_row(name, v, L, sc, ref=None):
        (p, pb), (w, wb) = boot.stats(sc)
        r = {"variant": v, "layer": L, "model": name, "auc": p, "auc_lo": ci(pb)[0], "auc_hi": ci(pb)[1],
             "within_auc": w, "within_lo": ci(wb)[0], "within_hi": ci(wb)[1]}
        if ref is not None:
            (rp, rpb), _ = ref
            r.update({"diff_vs_frozen": p - rp, "diff_lo": ci(pb - rpb)[0], "diff_hi": ci(pb - rpb)[1]})
        return r, ((p, pb), (w, wb))

    delta_rows, probe_rows, cov_rows = [], [], []
    for v in VARIANTS:
        feats = [f for f in feats_all if v != "within_resid" or f not in CONFOUND_FEATURES]
        F = winsorize(df[feats])
        logit = ctl.apply(ft_idx["logit"].to_numpy()[:, None], v)[:, 0]
        r, _ = stat_row("ft_logit", v, None, logit)
        delta_rows.append(r)
        print(f"  {v:12s} fine-tuned logit AUC {r['auc']:.3f} [{r['auc_lo']:.3f},{r['auc_hi']:.3f}]", flush=True)
        for L in layers:
            t0 = time.time()
            reps = {"frozen": np.load(EMB_ROOT / args.tag / f"layer_{L:02d}.npy")[frozen_rows].astype(np.float64),
                    "ft": np.load(ft_dir / f"layer_{L:02d}.npy").astype(np.float64)}
            scores = {name: stacked(F, E, y, groups, ctl, cv, v) for name, E in reps.items()}
            fr, fstat = stat_row("features", v, L, scores["frozen"]["features"])
            delta_rows.append(fr)
            ref = {}
            for name in ("frozen", "ft"):
                for part, label in (("rep", name), ("both", f"{name}+features")):
                    r, st = stat_row(label, v, L, scores[name][part], ref.get(part))
                    if name == "frozen":
                        ref[part] = st
                    delta_rows.append(r)
            r2 = {name: probe_r2(E, F, ctl, cv, v) for name, E in reps.items()}
            for j, f in enumerate(feats):
                probe_rows.append({"feature": f, "variant": v, "layer": L, "r2_frozen": r2["frozen"][j],
                                   "r2_ft": r2["ft"][j], "r2_change": r2["ft"][j] - r2["frozen"][j]})
            for name, E in reps.items():
                Z = StandardScaler().fit_transform(ctl.apply(E, v))
                Fc = ctl.apply(F, v)
                cov_rows.append({"variant": v, "layer": L, "rep": name,
                                 "mean_r2_dims": float(r2_score(Z, oof_multi(Fc, Z, cv), multioutput="raw_values").mean()),
                                 "r2_delta_score_from_features": r2_score(
                                     scores[name]["rep"], oof_multi(Fc, scores[name]["rep"][:, None], cv)[:, 0])})
            last = [x for x in delta_rows if x["variant"] == v and x["layer"] == L]
            get = lambda m: next(x for x in last if x["model"] == m)  # noqa: E731
            print(f"  {v:12s} L{L:2d}  features {get('features')['auc']:.3f}  frozen {get('frozen')['auc']:.3f}  "
                  f"fine-tuned {get('ft')['auc']:.3f} (diff {get('ft')['diff_vs_frozen']:+.3f} "
                  f"[{get('ft')['diff_lo']:+.3f},{get('ft')['diff_hi']:+.3f}])  ft+features {get('ft+features')['auc']:.3f}"
                  f"  | median probe R^2 frozen {np.median(r2['frozen']):.3f} -> ft {np.median(r2['ft']):.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(delta_rows).to_csv(RESULTS / f"ft_fold{args.fold}_delta.csv", index=False)
        pd.DataFrame(probe_rows).to_csv(RESULTS / f"ft_fold{args.fold}_probes.csv", index=False)
        pd.DataFrame(cov_rows).to_csv(RESULTS / f"ft_fold{args.fold}_coverage.csv", index=False)

    pr = pd.DataFrame(probe_rows).query("variant == 'within_resid'")
    best = pr.loc[pr.groupby("feature")["r2_change"].apply(lambda s: s.abs().idxmax())]
    print("\nwithin_resid: largest probe R^2 change per feature (fine-tuned - frozen):")
    print(best.sort_values("r2_change")[["feature", "layer", "r2_frozen", "r2_ft", "r2_change"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
