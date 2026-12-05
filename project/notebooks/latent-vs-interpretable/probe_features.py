"""Step 4a of plan.md: can each interpretable feature be read out of the embedding? Feature x layer x variant.

For every layer and control variant, one multi-target ridge (RidgeCV, a penalty per feature) predicts all library
features from the controlled embedding; out-of-fold R^2 per feature (5-fold grouped by post). The targets get the same
control as the embedding, so in within_resid the question is "does the embedding know this comment has more X than
expected for its length / time / depth, compared with the rest of its post". Binary features also get an AUC in the
raw variant (R^2 understates how well a 0/1 target is ranked).

Same sample, folds and controls as step 3. Output: results/probe_matrix.csv (feature, group, variant, layer, r2, auc)

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/probe_features.py [--layers 20]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_controls import ALPHAS, RESULTS, folds, library_features, load_sample, winsorize  # noqa: E402
from build_features import OUT_DIR  # noqa: E402
from controls import CONFOUND_FEATURES, VARIANTS, Controls  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-1.5b")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    args = ap.parse_args()
    df, rows = load_sample(args.tag)
    ctl, cv = Controls.from_frame(df), folds(df)
    layers = args.layers or json.loads((EMB_ROOT / args.tag / "run.json").read_text())["layers"]
    feats = library_features(df)
    group = pd.read_csv(OUT_DIR / "library_registry.csv").set_index("name")["group"]
    binary = [f for f in feats if set(np.unique(df[f])) <= {0, 1}]
    T_raw = winsorize(df[feats])
    print(f"{len(df):,} comments; {len(feats)} features ({len(binary)} binary); layers {layers}", flush=True)

    out = []
    for L in layers:
        E = np.load(EMB_ROOT / args.tag / f"layer_{L:02d}.npy")[rows].astype(np.float64)
        for v in VARIANTS:
            t0 = time.time()
            keep = [i for i, f in enumerate(feats) if v != "within_resid" or f not in CONFOUND_FEATURES]
            pred = np.zeros((len(df), len(keep)))
            T_all = np.zeros_like(pred)
            for tr, te in cv:
                X = ctl.apply(E, v, tr)
                T = ctl.apply(T_raw[:, keep], v, tr)
                T_all[te] = T[te]
                sx, st = StandardScaler().fit(X[tr]), StandardScaler().fit(T[tr])
                m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(sx.transform(X[tr]), st.transform(T[tr]))
                pred[te] = st.inverse_transform(m.predict(sx.transform(X[te])))
            for j, i in enumerate(keep):
                f = feats[i]
                auc = roc_auc_score(df[f], pred[:, j]) if (v == "raw" and f in binary) else np.nan
                out.append({"feature": f, "group": group.get(f, ""), "variant": v, "layer": L,
                            "r2": r2_score(T_all[:, j], pred[:, j]), "auc": auc})
            r2s = pd.DataFrame(out).query("variant == @v and layer == @L")["r2"]
            print(f"  layer {L:2d} {v:12s} median R^2 {r2s.median():.3f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(out).to_csv(RESULTS / "probe_matrix.csv", index=False)

    res = pd.DataFrame(out)
    best = res.loc[res.groupby(["feature", "variant"])["r2"].idxmax()]
    tab = best.pivot(index="feature", columns="variant", values="r2")[VARIANTS]
    tab["best_layer_resid"] = best[best.variant == "within_resid"].set_index("feature")["layer"]
    tab["group"] = group.reindex(tab.index)
    print("\nbest-layer R^2 per feature:\n" + tab.sort_values("within_resid", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
