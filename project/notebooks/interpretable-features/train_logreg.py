"""Model 1: L2 logistic regression on fine-grained interpretable features -> delta or not.

* 20 features in 10 groups (see GROUPS): the classifier sees every feature separately
  (8 fallacy types, good / evil / neutral moral words, years vs. other numbers, ...);
  the report groups them back together for the word-level views.
* Features are winsorized and standardized, so every coefficient is "change in log-odds of a
  delta per +1 SD of the feature".
* Only comments longer than --min-words (default 100) are used, so every row is a real argument.
* Out-of-fold predictions with GroupKFold by post; class_weight="balanced" so 0.5 is a
  meaningful threshold; 95% CIs from a post-clustered bootstrap of the full-data fit.
* Word-level attribution: the logit is additive, so each feature's effect is spread over the
  words that produce it, and a group's pixels are the sum of its features' effects at that word.

Outputs (project/notebooks/interpretable-features/results/):
    logreg_coefficients.csv, logreg_metrics.json, logreg_examples.json

Usage (repo root):
    .venv/bin/python project/notebooks/interpretable-features/train_logreg.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import load_text  # noqa: E402
from features import WORD_RE, annotate, extract  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
FEATURES_PATH = REPO_ROOT / "project" / "data" / "processed" / "cmv-features" / "matched-5" / "features.parquet"
RESULTS = HERE / "results"
FALLACY_DIR = REPO_ROOT / "project" / "data" / "processed" / "cmv-fallacy" / "matched-5"

FALLACY_CLASSES = ["appeal_to_authority", "appeal_to_majority", "appeal_to_nature", "appeal_to_tradition",
                   "appeal_to_worse_problems", "false_dilemma", "hasty_generalization", "slippery_slope"]
FALLACY_FEATS = [f"fallacy_{c}" for c in FALLACY_CLASSES]

# (key, long label, short label, member features). The classifier sees members separately.
GROUPS = [
    ("length", "Comment length", "Length", ["log_n_words"]),
    ("time", "Time since post", "Time", ["log_hours_since_post"]),
    ("source", "Cites a source", "Source", ["has_source"]),
    ("word_len", "Average word length", "Word length", ["avg_word_len"]),
    ("sent_len", "Average sentence length", "Sentence length", ["avg_sent_len"]),
    ("numbers", "Numbers and years", "Numbers", ["number_rate", "year_rate"]),
    ("hedges", "Hedges", "Hedges", ["hedge_rate"]),
    ("analogy", "Analogies", "Analogy", ["analogy_rate"]),
    ("moral", "Good / evil words", "Good / evil", ["moral_good_rate", "moral_bad_rate", "moral_frame_rate"]),
    ("fallacy", "Logical fallacies", "Fallacy", FALLACY_FEATS),
]
FEATS = [f for _k, _l, _s, fs in GROUPS for f in fs]
GROUP_OF_FEAT = {f: k for k, _l, _s, fs in GROUPS for f in fs}
BASE_FEATS = ["log_n_words", "number_rate", "has_source", "log_hours_since_post",
              "avg_word_len", "avg_sent_len", "hedge_rate", "analogy_rate"]

LABELS = {
    "log_n_words": "Comment length (log words)",
    "log_hours_since_post": "Time since post (log hours)",
    "has_source": "Cites a source (link or phrase)",
    "avg_word_len": "Average word length",
    "avg_sent_len": "Average sentence length",
    "number_rate": "Numbers, excluding years (per 100 words)",
    "year_rate": "Years (per 100 words)",
    "hedge_rate": "Hedges (per 100 words)",
    "analogy_rate": "Analogies (per 100 words)",
    "moral_good_rate": "Good-moral words: righteous, noble (per 100 words)",
    "moral_bad_rate": "Evil words: evil, immoral, wicked (per 100 words)",
    "moral_frame_rate": "Moral framing: moral, ethics (per 100 words)",
    **{f"fallacy_{c}": f"Fallacy: {c.replace('_', ' ')} (mean P)" for c in FALLACY_CLASSES},
}
SUBLABELS = {  # short names used inside multi-feature groups
    "number_rate": "Other numbers", "year_rate": "Years",
    "moral_good_rate": "Good words", "moral_bad_rate": "Evil words", "moral_frame_rate": "Moral framing",
    **{f"fallacy_{c}": c.replace("_", " ") for c in FALLACY_CLASSES},
}
# Features whose effect sits on specific words, and which annotate() group finds them.
TOKEN_GROUP = {"number_rate": "numbers", "year_rate": "years", "has_source": "sources", "hedge_rate": "hedges",
               "analogy_rate": "analogies", "moral_good_rate": "moral_good", "moral_bad_rate": "moral_bad",
               "moral_frame_rate": "moral_frame"}
QUADRANTS = [("correct_delta", True, True), ("correct_none", False, True),
             ("missed_delta", True, False), ("false_alarm", False, False)]  # (name, truth, correct)


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    n = df["n_words"].clip(lower=1)
    cols = {
        "log_n_words": np.log1p(df["n_words"]), "log_hours_since_post": df["log_hours_since_post"],
        "has_source": df["has_source"].astype(float), "avg_word_len": df["avg_word_len"],
        "avg_sent_len": df["avg_sent_len"], "number_rate": df["number_rate"], "year_rate": df["year_rate"],
        "hedge_rate": df["hedge_rate"], "analogy_rate": df["n_analogies"] * 100.0 / n,
        "moral_good_rate": df["moral_good_rate"], "moral_bad_rate": df["moral_bad_rate"],
        "moral_frame_rate": df["moral_frame_rate"],
        **{f: df[f] for f in FALLACY_FEATS},
    }
    return pd.DataFrame(cols)[FEATS]


def winsorize_bounds(X: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1st/99th percentile; for zero-inflated rates (mostly 0) the 99th percentile of the non-zero values."""
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    for f in X.columns:
        if (X[f] == 0).mean() > 0.7:
            nz = X.loc[X[f] > 0, f]
            lo[f], hi[f] = 0.0, float(nz.quantile(0.99)) if len(nz) else 0.0
    return lo, hi


# --------------------------------------------------------------------------- #
# Fallacy model outputs (from fallacy-analysis/score_comments.py)
# --------------------------------------------------------------------------- #
def load_fallacy_scores() -> pd.DataFrame:
    """Mean per-class probability over each comment's windows (sums with P(none) to 1)."""
    cols = ["comment_id"] + [f"p_{c}" for c in FALLACY_CLASSES]
    win = ds.dataset(FALLACY_DIR / "windows", format="parquet").to_table(columns=cols).to_pandas()
    mean = win.groupby("comment_id").mean()
    mean.columns = [f"fallacy_{c[2:]}" for c in mean.columns]
    return mean.reset_index()


def load_windows(comment_ids: list[str]) -> dict[str, pd.DataFrame]:
    """Per-window text and class probabilities for the given comments, in window order."""
    table = ds.dataset(FALLACY_DIR / "windows", format="parquet").to_table(
        filter=pc.field("comment_id").isin(comment_ids)).to_pandas()
    return {cid: g.sort_values("window") for cid, g in table.groupby("comment_id")}


def locate_windows(ann: dict, wins: pd.DataFrame):
    """Find each scored window's words inside the annotated token stream.

    Returns [(first_token, last_token, {class: P}, P(fallacy), note)] or None if any window can't be placed.
    """
    aw = [(w.lower(), i) for i, t in enumerate(ann["tokens"]) if t["wlen"] for w in WORD_RE.findall(t["t"])]
    words = [w for w, _ in aw]
    out, start = [], 0
    for _, row in wins.iterrows():
        seq = [w.lower() for w in WORD_RE.findall(row["text"].replace("[URL]", " "))]
        if not seq:
            return None
        k = next((j for j in range(start, len(words) - len(seq) + 1) if words[j:j + len(seq)] == seq), None)
        if k is None:
            return None
        probs = {c: float(row[f"p_{c}"]) for c in FALLACY_CLASSES}
        p_fallacy = 1.0 - float(row["p_none"])
        top = max(probs, key=probs.get)
        note = f"most likely {top.replace('_', ' ')} ({probs[top]:.0%}); fallacy probability {p_fallacy:.0%}"
        out.append((aw[k][1], aw[k + len(seq) - 1][1], probs, p_fallacy, note))
        start = k + 1
    return out


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def make_clf() -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)


# --------------------------------------------------------------------------- #
# Word-level attribution
# --------------------------------------------------------------------------- #
def attribute(ann: dict, x_raw: dict, x_clip: dict, coef: np.ndarray, mean: np.ndarray, scale: np.ndarray,
              windows: list):
    """Per-feature effects C_f = w_f * z_f, and per-word display values.

    Per feature, a word's value is the feature's *total* effect (log-odds) shown on the words that produce it:
      matched words (numbers, years, hedges, analogies, sources, good/evil/moral words) -> C_f; when the
         feature is absent its effect applies to the whole comment, so every word shows C_f;
      length, time        -> C_f on every word;
      word length         -> (w/sd) * (letters - mean) on words: long words push, short words pull;
      sentence length     -> the same, weighted by each word's sentence length;
      one fallacy class   -> each 3-sentence window's share (P(class) - mean) spread over its words.
    A group's value at a word is the sum of its features' values there (None only if none apply).
    Returns (contrib per feature, contrib per group, per-feature panels, per-group panels, per-group notes).
    """
    toks, T = ann["tokens"], len(ann["tokens"])
    idx = {f: i for i, f in enumerate(FEATS)}
    contrib = {f: float(coef[i] * (x_clip[f] - mean[i]) / scale[i]) for f, i in idx.items()}
    sub: dict[str, list] = {}
    word_idx = [i for i, t in enumerate(toks) if t["wlen"]]

    def uniform(f):
        return [round(contrib[f], 4)] * T

    def clip_factor(f):  # winsorizing changes the total; rescale the per-word shape to match
        denom = x_raw[f] - mean[idx[f]]
        return (x_clip[f] - mean[idx[f]]) / denom if abs(denom) > 1e-9 else 1.0

    best_note: list = [None] * T
    for f in FEATS:
        i = idx[f]
        w, mu, sd = coef[i], mean[i], scale[i]
        if f in ("log_n_words", "log_hours_since_post"):
            sub[f] = uniform(f)
        elif f in TOKEN_GROUP:
            hit = {j for g in ann["groups"][TOKEN_GROUP[f]] for j in g}
            sub[f] = uniform(f) if not hit else [round(contrib[f], 4) if j in hit else None for j in range(T)]
        elif f == "avg_word_len":
            k = clip_factor(f)
            sub[f] = [round(float(w / sd * (t["wlen"] - mu) * k), 4) if t["wlen"] else None for t in toks]
        elif f == "avg_sent_len":
            k = clip_factor(f)
            sent_len: dict[int, int] = {}
            for t in toks:
                if t["wlen"]:
                    sent_len[t["sent"]] = sent_len.get(t["sent"], 0) + 1
            n_w, n_s = len(word_idx), max(len(sent_len), 1)
            sub[f] = [round(float(w / sd * (sent_len[t["sent"]] - mu) * n_w / (n_s * sent_len[t["sent"]]) * k), 4)
                      if t["wlen"] else None for t in toks]
        else:  # fallacy class
            cls, k, n_win = f[len("fallacy_"):], clip_factor(f), len(windows)
            share, covered = np.zeros(T), set()
            for lo_t, hi_t, probs, p_fallacy, note in windows:
                span = range(lo_t, hi_t + 1)
                for j in span:
                    share[j] += w / sd * (probs[cls] - mu) / n_win / len(span)
                    covered.add(j)
                    if f == FALLACY_FEATS[0] and (best_note[j] is None or p_fallacy > best_note[j][0]):
                        best_note[j] = (p_fallacy, note)
            assert abs(share.sum() * k - contrib[f]) < 1e-6, (f, share.sum() * k, contrib[f])
            sub[f] = [round(float(share[j] * k * len(covered)), 4) if j in covered else None for j in range(T)]

    gcontrib, panels = {}, {}
    for key, _label, _short, feats in GROUPS:
        gcontrib[key] = sum(contrib[f] for f in feats)
        cols = [sub[f] for f in feats]
        panels[key] = [None if all(c[j] is None for c in cols) else round(sum(c[j] or 0.0 for c in cols), 4)
                       for j in range(T)]
    notes = {"fallacy": [b[1] if b else None for b in best_note]}
    return contrib, gcontrib, sub, panels, notes


def encode(panel: list):
    """Uniform panels (every word identical) are stored as {"u": value} to keep the report small."""
    return {"u": panel[0]} if panel and all(v == panel[0] for v in panel) else panel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--per-quadrant", type=int, default=3)
    ap.add_argument("--min-words", type=int, default=100, help="keep only comments with MORE words than this")
    ap.add_argument("--max-tokens", type=int, default=240, help="largest comment shown in the overview grid")
    ap.add_argument("--max-detail-words", type=int, default=300, help="longest comment shown in a group's top examples")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    df = pd.read_parquet(FEATURES_PATH)
    n_all = len(df)
    df = df.merge(load_fallacy_scores(), on="comment_id", how="inner")  # drops the 1 comment with no scored window
    df = df[df["n_words"] > args.min_words].reset_index(drop=True)
    print(f"kept {len(df):,} of {n_all:,} comments with > {args.min_words} words and a fallacy score")
    X = build_matrix(df)
    y = df["got_delta_op"].to_numpy().astype(int)
    groups = df["post_id"].to_numpy()
    lo, hi = winsorize_bounds(X)
    Xc = X.clip(lo, hi, axis=1)
    print(f"{len(df):,} comments, {y.mean():.1%} delta, {len(set(groups)):,} posts, {len(FEATS)} features")

    # ---- out-of-fold predictions ------------------------------------------------
    folds = list(GroupKFold(n_splits=5).split(Xc, y, groups))
    oof = np.zeros(len(df))
    fold_of = np.zeros(len(df), dtype=int)
    fold_models = []
    for k, (tr, te) in enumerate(folds):
        sc = StandardScaler().fit(Xc.iloc[tr])
        clf = make_clf().fit(sc.transform(Xc.iloc[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(Xc.iloc[te]))[:, 1]
        fold_of[te] = k
        fold_models.append((sc.mean_, sc.scale_, clf.coef_[0], float(clf.intercept_[0])))

    def cv_scores(cols: list[str]) -> dict:
        p = np.zeros(len(df))
        for tr, te in folds:
            sc = StandardScaler().fit(Xc.iloc[tr][cols])
            p[te] = make_clf().fit(sc.transform(Xc.iloc[tr][cols]), y[tr]).predict_proba(sc.transform(Xc.iloc[te][cols]))[:, 1]
        return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
                "accuracy_at_0.5": float(((p >= 0.5) == y).mean())}

    metrics = {
        "min_words": args.min_words, "n_comments_before_filter": n_all,
        "n_comments": len(df), "n_posts": int(len(set(groups))), "delta_rate": float(y.mean()), "n_features": len(FEATS),
        "full_model": cv_scores(FEATS),
        "base_8_features": cv_scores(BASE_FEATS),
        "length_only": cv_scores(["log_n_words"]),
        "length_and_time": cv_scores(["log_n_words", "log_hours_since_post"]),
        "no_length": cv_scores([f for f in FEATS if f != "log_n_words"]),
        "no_length_no_time": cv_scores([f for f in FEATS if f not in ("log_n_words", "log_hours_since_post")]),
        "time_only": cv_scores(["log_hours_since_post"]),
        "accuracy_at_0.5": float(((oof >= 0.5) == y).mean()),
    }
    print(json.dumps(metrics, indent=2))

    # ---- full-data fit + clustered bootstrap -------------------------------------
    sc = StandardScaler().fit(Xc)
    Z = sc.transform(Xc)
    full = make_clf().fit(Z, y)
    # Second model without length and time (same standardized columns), bootstrapped on the same post resamples.
    keep = [i for i, f in enumerate(FEATS) if f not in ("log_n_words", "log_hours_since_post")]
    full_r = make_clf().fit(Z[:, keep], y)
    rng = np.random.default_rng(args.seed)
    post_rows = pd.Series(np.arange(len(df))).groupby(groups).apply(np.array)
    boots, boots_r = [], []
    for _ in range(args.n_boot):
        pick = rng.integers(0, len(post_rows), len(post_rows))
        rows = np.concatenate(post_rows.iloc[pick].to_numpy())
        boots.append(make_clf().fit(Z[rows], y[rows]).coef_[0])
        boots_r.append(make_clf().fit(Z[rows][:, keep], y[rows]).coef_[0])
    boots = np.array(boots)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5], axis=0)
    r_lo, r_hi = np.percentile(np.array(boots_r), [2.5, 97.5], axis=0)

    def spread(vals: np.ndarray) -> np.ndarray:  # refit values for kept features, NaN for length/time
        out = np.full(len(FEATS), np.nan)
        out[keep] = vals
        return out
    refit_coef = spread(full_r.coef_[0])
    coefs = pd.DataFrame({
        "feature": FEATS, "group": [GROUP_OF_FEAT[f] for f in FEATS], "label": [LABELS[f] for f in FEATS],
        "sublabel": [SUBLABELS.get(f, LABELS[f]) for f in FEATS], "sd": sc.scale_,
        "coef_per_sd": full.coef_[0], "ci_low": ci_lo, "ci_high": ci_hi, "odds_ratio_per_sd": np.exp(full.coef_[0]),
        "or_low": np.exp(ci_lo), "or_high": np.exp(ci_hi),
        # Refit without length and time (NaN for those two)
        "refit_coef_per_sd": refit_coef, "refit_ci_low": spread(r_lo), "refit_ci_high": spread(r_hi),
        "refit_odds_ratio": np.exp(refit_coef), "refit_or_low": np.exp(spread(r_lo)), "refit_or_high": np.exp(spread(r_hi)),
    })
    coefs.to_csv(RESULTS / "logreg_coefficients.csv", index=False)
    print(coefs[["feature", "coef_per_sd", "ci_low", "ci_high", "refit_coef_per_sd", "refit_ci_low", "refit_ci_high"]].round(3).to_string(index=False))

    # ---- examples: build word-level attributions ----------------------------------
    pred = oof >= 0.5
    n_words = df["n_words"].to_numpy()
    quad_mask = {name: (y == int(truth)) & ((pred == (y == 1)) == correct) for name, truth, correct in QUADRANTS}
    cache: dict[int, dict | None] = {}
    text_cache: dict[str, str | None] = {}
    wins_cache: dict[str, pd.DataFrame] = {}

    def prefetch(rows) -> None:
        ids = [df.at[i, "comment_id"] for i in rows if df.at[i, "comment_id"] not in text_cache]
        if ids:
            text_cache.update(load_text(ids))
            for cid in ids:
                text_cache.setdefault(cid, None)
            wins_cache.update(load_windows(ids))

    def make_example(i: int, max_tokens: int) -> dict | None:
        if i not in cache:
            cid = df.at[i, "comment_id"]
            body = text_cache.get(cid)
            ann, ex = annotate(body), extract(body)
            wins = wins_cache.get(cid)
            located = locate_windows(ann, wins) if wins is not None else None
            g = ann["groups"]
            if located is None or ann["n_words"] != ex["n_words"] or len(g["numbers"]) != ex["n_numbers"] \
                    or len(g["years"]) != ex["n_years"] or len(g["hedges"]) != ex["n_hedges"] \
                    or len(g["moral_good"]) != ex["n_moral_good"] or len(g["moral_bad"]) != ex["n_moral_bad"] \
                    or len(g["moral_frame"]) != ex["n_moral_frame"]:
                cache[i] = None  # annotation disagrees with extract() / fallacy windows can't be placed
            else:
                mean, scale, coef, b = fold_models[fold_of[i]]
                x_raw, x_clip = X.iloc[i].to_dict(), Xc.iloc[i].to_dict()
                contrib, gcontrib, sub, panels, notes = attribute(ann, x_raw, x_clip, coef, mean, scale, located)
                assert abs(sigmoid(b + sum(contrib.values())) - oof[i]) < 1e-6
                cache[i] = {
                    "comment_id": cid, "truth": int(y[i]), "p_delta": float(oof[i]), "n_tokens": len(ann["tokens"]),
                    "contrib": {f: round(v, 4) for f, v in contrib.items()}, "gcontrib": {k: round(v, 4) for k, v in gcontrib.items()},
                    "raw": {f: round(float(x_raw[f]), 3) for f in FEATS},
                    "tokens": [t["t"] for t in ann["tokens"]], "panels": panels, "sub": sub, "notes": notes,
                }
        ex = cache[i]
        return ex if ex is not None and ex["n_tokens"] <= max_tokens else None

    def pack(ex: dict, keep_groups: list[str]) -> dict:
        feats = [f for k in keep_groups for f in dict((g[0], g[3]) for g in GROUPS)[k]]
        out = {k: v for k, v in ex.items() if k not in ("panels", "sub", "notes")}
        out["panels"] = {k: encode(ex["panels"][k]) for k in keep_groups}
        out["sub"] = {f: encode(ex["sub"][f]) for f in feats}
        out["notes"] = {k: v for k, v in ex["notes"].items() if k in keep_groups}
        return out

    all_groups = [g[0] for g in GROUPS]
    # (a) random examples for the overview grid
    rs = np.random.default_rng(args.seed + 1)
    examples = []
    for name, truth, correct in QUADRANTS:
        mask = quad_mask[name] & df["n_words"].between(args.min_words + 1, args.max_tokens - 20).to_numpy()
        cand = rs.permutation(np.flatnonzero(mask))[:60]
        prefetch(cand)
        kept = 0
        for i in cand:
            ex = make_example(int(i), args.max_tokens)
            if ex is None:
                continue
            examples.append({"quadrant": name, **pack(ex, all_groups)})
            kept += 1
            if kept == args.per_quadrant:
                break
        print(f"{name}: {kept} examples")

    # (b) per group and outcome: the comments where the group's net effect on the prediction was largest
    contrib_mat = np.zeros((len(df), len(FEATS)))
    for k, (_, te) in enumerate(folds):
        mean, scale, coef, _b = fold_models[k]
        contrib_mat[te] = coef * (Xc.iloc[te].to_numpy() - mean) / scale
    tie_break = np.random.default_rng(args.seed + 2).random(len(df))
    ranked: dict[tuple[str, str], np.ndarray] = {}
    for key, _l, _s, feats in GROUPS:
        net = contrib_mat[:, [FEATS.index(f) for f in feats]].sum(axis=1)
        for name, _t, _c in QUADRANTS:
            pool = np.flatnonzero(quad_mask[name] & (n_words <= args.max_detail_words))
            order = np.lexsort((tie_break[pool], -np.round(np.abs(net[pool]), 4)))
            ranked[(key, name)] = pool[order][:40]
    prefetch(sorted({int(i) for v in ranked.values() for i in v}))
    top: dict[str, dict[str, list]] = {}
    for key, *_ in GROUPS:
        top[key] = {}
        for name, _t, _c in QUADRANTS:
            picked = []
            for i in ranked[(key, name)]:
                ex = make_example(int(i), args.max_detail_words + 40)
                if ex is not None:
                    picked.append(pack(ex, [key]))
                if len(picked) == args.per_quadrant:
                    break
            top[key][name] = picked
        print(f"top examples for {key}: {[len(v) for v in top[key].values()]}")

    groups_meta = [{"key": k, "label": lab, "short": sh, "features": fs} for k, lab, sh, fs in GROUPS]
    (RESULTS / "logreg_metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "logreg_examples.json").write_text(json.dumps(
        {"features": FEATS, "labels": LABELS, "sublabels": SUBLABELS, "groups": groups_meta,
         "examples": examples, "top": top}, ensure_ascii=False))
    print(f"wrote results to {RESULTS}")


if __name__ == "__main__":
    main()
