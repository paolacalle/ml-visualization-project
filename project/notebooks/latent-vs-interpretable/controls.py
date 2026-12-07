"""Confound control (step 3 of plan.md), applied identically to features and embeddings.

Variants:
    raw            X unchanged
    within         X minus its post mean (removes topic / post effects)
    within_resid   within, then residualized on within-post-centered confound bases:
                   splines of log words, log tokens, log hours since post, plus depth dummies (0, 1, 2, 3, 4, 5+).
                   Centering the basis too makes this the Frisch-Waugh equivalent of a regression with post
                   fixed effects + confounds. Comment score is NOT a confound: it is counted after the discussion
                   and is partly an outcome of persuasion.

Leakage: the post mean uses only that post's rows, and CV is grouped by post, so a post's centering never sees the
other side of a split. The residualizing coefficients are fit on train rows only and applied to all rows.

All operations are linear in X's columns, so they commute with column-wise linear maps (e.g. a fixed PCA), but
only *linear* confound information is removed: check_controls.py measures what survives nonlinearly.

Usage:
    ctl = Controls.from_frame(df)                     # df: post_id, n_words, n_tokens, hours_since_post, depth
    Xc = ctl.apply(X, "within_resid", train_idx)      # all rows, fitted on train_idx
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

VARIANTS = ["raw", "within", "within_resid"]
# Features that ARE confounds: meaningless once residualized, dropped from feature sets in within_resid.
CONFOUND_FEATURES = {"log_n_words", "log_hours_since_post"}


def confound_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_words": np.log1p(df["n_words"].to_numpy(float)),
        "log_tokens": np.log1p(df["n_tokens"].to_numpy(float)),
        "log_hours": np.log1p(df["hours_since_post"].to_numpy(float)),
        "depth": df["depth"].to_numpy(int),
    })


def center(X: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Subtract each group's mean (rows grouped by integer codes)."""
    X = np.asarray(X, dtype=np.float64)
    sums = np.zeros((n_groups, X.shape[1]))
    np.add.at(sums, codes, X)
    counts = np.bincount(codes, minlength=n_groups)[:, None]
    return X - (sums / np.maximum(counts, 1))[codes]


@dataclass
class Controls:
    codes: np.ndarray   # post index per row
    n_posts: int
    basis_c: np.ndarray  # within-post-centered confound basis [n, k]
    basis_names: list[str]

    @classmethod
    def from_frame(cls, df: pd.DataFrame, n_knots: int = 5) -> "Controls":
        codes, uniq = pd.factorize(df["post_id"])
        c = confound_frame(df)
        cols, names = [], []
        for v in ["log_words", "log_tokens", "log_hours"]:
            # Quantile knots, no intercept column (the centering removes constants anyway).
            sp = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=False)
            b = sp.fit_transform(c[[v]])
            cols.append(b)
            names += [f"{v}_s{i}" for i in range(b.shape[1])]
        depth = np.clip(c["depth"].to_numpy(), 0, 5)
        for lev in range(1, 6):  # depth 0 is the reference level
            cols.append((depth == lev).astype(float)[:, None])
            names.append(f"depth_{lev}{'+' if lev == 5 else ''}")
        basis = np.hstack(cols)
        return cls(codes, len(uniq), center(basis, codes, len(uniq)), names)

    def apply(self, X: np.ndarray, variant: str, train_idx: np.ndarray | None = None) -> np.ndarray:
        if variant == "raw":
            return np.asarray(X, dtype=np.float64)
        Xc = center(X, self.codes, self.n_posts)
        if variant == "within":
            return Xc
        if variant == "within_resid":
            tr = np.arange(len(Xc)) if train_idx is None else train_idx
            coef, *_ = np.linalg.lstsq(self.basis_c[tr], Xc[tr], rcond=None)
            return Xc - self.basis_c @ coef
        raise ValueError(variant)


def within_post_auc(y: np.ndarray, score: np.ndarray, posts: np.ndarray) -> float:
    """Mean over posts with both classes of the AUC among that post's comments (ties count 1/2)."""
    from scipy.stats import rankdata
    df = pd.DataFrame({"y": y, "s": score, "p": posts})
    aucs, weights = [], []
    for _, g in df.groupby("p", sort=False):
        n1 = int(g["y"].sum())
        n0 = len(g) - n1
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(g["s"].to_numpy())
        aucs.append((r[g["y"].to_numpy() == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        weights.append(n1 * n0)
    return float(np.average(aucs, weights=weights))  # weighted by number of pairs = pooled within-post pairs
