"""Build the data files for the D3 prototypes from the raw CMV archive.

Run from the repository root in the project environment (needs pandas, scikit-learn, vaderSentiment):

    conda activate ml-viz
    python project/visualizations/prototypes/build_prototype_data.py

Inputs: data/raw/pair_task/*.jsonlist.bz2, data/raw/all/train_period_data.jsonlist.bz2 and the
submission-time cache that eda/cmv_archive.load_submission_stats() writes to data/interim/.
Outputs: project/visualizations/prototypes/data/*.js, each assigning one key of window.PROTO_DATA.

Numbers here are recomputed from the raw files with one simple tokenizer (mirrored in the
"Write to win" JavaScript), so they can differ slightly from teammates' notebooks.
"""

from __future__ import annotations

import bz2
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eda"))
from cmv_archive import clean_text, load_submission_stats  # noqa: E402
from features import PHRASES, WORDS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import is_clean, is_sensitive, mask, topic_ok  # noqa: E402

RAW = REPO / "data" / "raw"
OUT = Path(__file__).resolve().parent / "data"
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
URL_RE = re.compile(r"https?://|www\.", re.I)
NUMBER_RE = re.compile(r"(?<![A-Za-z])\d[\d,.]*%?")  # 12, 3.5, 40%, 1,000 (not "mp3")
DELTA_CONFIRM_RE = re.compile(r"Confirmed: 1 delta awarded to /u/([A-Za-z0-9_-]+)", re.I)
RATE_FEATURES = ["question", "you", "i", "we", "hedges", "certainty", "causal", "research", "contrast",
                 "examples", "acknowledge", "hostile"]
N_TOPICS = 10
SEED = 7


# ---------------------------------------------------------------- text features (mirrored in JS)

def strip_quotes(body: str) -> str:
    return "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(">"))


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def phrase_count(token_list: list[str], phrase: str) -> int:
    target = phrase.split()
    n = len(target)
    return sum(token_list[i:i + n] == target for i in range(len(token_list) - n + 1))


def reply_features(body: str) -> dict[str, float]:
    text = strip_quotes(body)
    toks = tokens(text)
    words = max(len(toks), 1)
    counts = {name: sum(t in WORDS[name] for t in toks) for name in ("you", "i", "we", "hedges",
                                                                     "certainty", "causal", "research",
                                                                     "contrast", "hostile")}
    counts["hedges"] += sum(phrase_count(toks, p) for p in PHRASES["hedges"])
    counts["examples"] = sum(phrase_count(toks, p) for p in PHRASES["examples"])
    counts["acknowledge"] = sum(phrase_count(toks, p) for p in PHRASES["acknowledge"])
    counts["question"] = text.count("?")
    feats = {f"{name}_rate": 100 * counts[name] / words for name in RATE_FEATURES}
    feats["log_words"] = float(np.log1p(len(toks)))
    feats["has_link"] = float(bool(URL_RE.search(text)))
    feats["quotes"] = float(any(line.lstrip().startswith(">") for line in body.splitlines()))
    feats["words"] = len(toks)
    feats["numbers"] = len(NUMBER_RE.findall(text))
    feats.update({f"{name}_count": counts[name] for name in RATE_FEATURES})
    return feats


MODEL_FEATURES = ["log_words"] + [f"{n}_rate" for n in RATE_FEATURES] + ["has_link", "quotes"]


# ---------------------------------------------------------------- loading

def read_jsonlist(path: Path):
    with bz2.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def load_pairs(split: str, op_created: dict[str, float]) -> list[dict]:
    pairs = []
    for i, r in enumerate(read_jsonlist(RAW / f"pair_task/{split}_pair_data.jsonlist.bz2")):
        sides = {}
        for label, key in (("win", "positive"), ("lose", "negative")):
            opening = r[key]["comments"][0]
            created = op_created.get(r["op_name"])
            sides[label] = {"body": opening["body"], "created": opening["created_utc"],
                            "delay_h": None if created is None else (opening["created_utc"] - created) / 3600,
                            **reply_features(opening["body"])}
        pairs.append({"idx": i, "op_name": r["op_name"], "op_title": r["op_title"], "op_text": r["op_text"], **sides})
    return pairs


def op_creation_times() -> dict[str, float]:
    stats = pd.concat([load_submission_stats("train"), load_submission_stats("heldout")])
    return dict(zip(stats.op_name, stats.op_created))


def write_js(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (OUT / f"{name}.js").write_text(f"(window.PROTO_DATA=window.PROTO_DATA||{{}}).{name}={body};\n")
    print(f"  {name}.js  {len(body) / 1024:,.0f} KB")


# ---------------------------------------------------------------- topics (prototype 6, also used by 1)

def topic_map(pairs: list[dict]) -> tuple[dict[str, int], dict[str, tuple[float, float]], list[dict]]:
    ops = pd.DataFrame([{"op": p["op_name"], "title": p["op_title"], "text": p["op_text"]} for p in pairs]).drop_duplicates("op")
    docs = (ops.title + " " + ops.text.map(lambda t: clean_text(t, drop_quotes=False, drop_edits=True))).str.replace(r"\bcmv\b", " ", regex=True, case=False)
    tfidf = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.4, sublinear_tf=True, max_features=20000)
    matrix = tfidf.fit_transform(docs)
    reduced = normalize(TruncatedSVD(60, random_state=SEED).fit_transform(matrix))
    labels = KMeans(N_TOPICS, n_init=10, random_state=SEED).fit_predict(reduced)
    coords = TSNE(2, perplexity=35, init="pca", random_state=SEED).fit_transform(reduced)
    coords = (coords - coords.min(0)) / (coords.max(0) - coords.min(0))
    terms = np.array(tfidf.get_feature_names_out())
    topics = []
    for k in range(N_TOPICS):
        centroid = np.asarray(matrix[labels == k].mean(0)).ravel()
        topics.append({"id": k, "terms": terms[centroid.argsort()[::-1][:4]].tolist(), "n": int((labels == k).sum())})
    return (dict(zip(ops.op, labels.tolist())),
            {op: (round(float(x), 4), round(float(y), 4)) for op, (x, y) in zip(ops.op, coords)},
            topics)


# ---------------------------------------------------------------- prototypes 1, 3, 6: pair-level dots

def build_dots(pairs: list[dict], topic_of: dict[str, int], xy: dict, topics: list[dict]) -> None:
    rows = []
    for p in pairs:
        w, l = p["win"], p["lose"]
        rows.append([w["words"], l["words"],
                     None if w["delay_h"] is None else round(w["delay_h"], 3),
                     None if l["delay_h"] is None else round(l["delay_h"], 3),
                     topic_of[p["op_name"]], p["op_name"],
                     int(w["has_link"]), int(l["has_link"]), int(w["numbers"] > 0), int(l["numbers"] > 0)])
    ops = {op: {"x": x, "y": y, "t": topic_of[op]} for op, (x, y) in xy.items()}
    titles = {p["op_name"]: p["op_title"] if topic_ok(p["op_title"]) else None for p in pairs}  # None: not shown
    write_js("dots", {"columns": ["win_words", "lose_words", "win_delay_h", "lose_delay_h", "topic", "op",
                                  "win_link", "lose_link", "win_numbers", "lose_numbers"],
                      "rows": rows, "topics": topics, "ops": ops, "titles": titles})


# ---------------------------------------------------------------- prototype 2: write to win

def shown_pair_is_clean(p: dict) -> bool:
    """Pairs shown in full (title, post, both replies) must pass the classroom filter."""
    return topic_ok(p["op_title"], p["op_text"]) and is_clean(p["win"]["body"], p["lose"]["body"])


def diff_matrix(pairs: list[dict]) -> np.ndarray:
    return np.array([[p["win"][f] - p["lose"][f] for f in MODEL_FEATURES] for p in pairs])


def fit_pairwise(diffs: np.ndarray) -> tuple[LogisticRegression, np.ndarray]:
    scale = diffs.std(0)
    scale[scale == 0] = 1
    X = np.vstack([diffs / scale, -diffs / scale])
    y = np.r_[np.ones(len(diffs)), np.zeros(len(diffs))]
    return LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(X, y), scale


def pair_accuracy(model: LogisticRegression, scale: np.ndarray, diffs: np.ndarray) -> float:
    return float((model.decision_function(diffs / scale) > 0).mean())


def build_write(train: list[dict], heldout: list[dict]) -> None:
    full, full_scale = fit_pairwise(diff_matrix(train))
    length_only, length_scale = fit_pairwise(diff_matrix(train)[:, :1])
    examples = [p for p in heldout
                if 60 <= p["win"]["words"] <= 230 and 60 <= p["lose"]["words"] <= 230 and len(p["op_text"]) < 1600
                and shown_pair_is_clean(p)]
    rng = np.random.default_rng(SEED)
    chosen = [examples[i] for i in sorted(rng.choice(len(examples), 6, replace=False))]
    write_js("write", {
        "features": MODEL_FEATURES, "coef": full.coef_[0].round(5).tolist(), "scale": full_scale.round(5).tolist(),
        "heldout_accuracy": round(pair_accuracy(full, full_scale, diff_matrix(heldout)), 4),
        "length_only_accuracy": round(pair_accuracy(length_only, length_scale, diff_matrix(heldout)[:, :1]), 4),
        "train_pairs": len(train), "heldout_pairs": len(heldout),
        "lexicons": {k: sorted(v) for k, v in WORDS.items()},
        "phrases": {k: v for k, v in PHRASES.items() if k in ("hedges", "examples", "acknowledge")},
        "examples": [{"title": p["op_title"], "op": mask(clean_text(p["op_text"], drop_quotes=False, drop_edits=True)[:1400]),
                      "win": mask(p["win"]["body"]), "lose": mask(p["lose"]["body"])} for p in chosen],
    })


# ---------------------------------------------------------------- prototype 7: x-ray

def build_xray(train: list[dict], heldout: list[dict]) -> None:
    replies = [side for p in train for side in (p["win"], p["lose"]) if side["words"] >= 5]
    frame = pd.DataFrame(replies)
    frame["decile"] = pd.qcut(frame.words, 10, labels=False, duplicates="drop")
    categories = ["hedges", "certainty", "you", "causal", "research", "examples", "question", "contrast"]
    by_decile = frame.groupby("decile").agg(words=("words", "median"), **{c: (f"{c}_count", "mean") for c in categories})
    matched = [p for p in heldout if abs(p["win"]["words"] - p["lose"]["words"]) <= 30
               and 70 <= p["win"]["words"] <= 200 and 70 <= p["lose"]["words"] <= 200 and shown_pair_is_clean(p)]
    rng = np.random.default_rng(SEED + 1)
    chosen = [matched[i] for i in sorted(rng.choice(len(matched), 8, replace=False))]
    write_js("xray", {
        "categories": categories,
        "deciles": by_decile.reset_index().round(3).to_dict("records"),
        "pairs": [{"title": p["op_title"], "win": mask(p["win"]["body"]), "lose": mask(p["lose"]["body"])} for p in chosen],
        "lexicons": {k: sorted(v) for k, v in WORDS.items()},
        "phrases": {k: v for k, v in PHRASES.items() if k in ("hedges", "examples")},
        "replies": len(replies),
    })


# ---------------------------------------------------------------- prototypes 4 and 5: full archive

def delta_awards(submission: dict) -> dict[str, dict]:
    """Winning comment id -> the OP comment that awarded it, from DeltaBot confirmations."""
    by_name = {c.get("name"): c for c in submission["comments"]}
    awards = {}
    for c in submission["comments"]:
        if c.get("author") != "DeltaBot":
            continue
        match = DELTA_CONFIRM_RE.search(c.get("body") or "")
        awarding = by_name.get(c.get("parent_id"))
        winner = by_name.get(awarding.get("parent_id")) if awarding else None
        if match and winner and awarding.get("author") == submission["author"] \
                and winner.get("author") in (match.group(1), "[deleted]"):
            awards[winner["name"]] = awarding
    return awards


def op_delta_awards(submission: dict) -> dict[str, float]:
    """Comment id -> time the OP awarded it a delta."""
    return {name: awarding["created_utc"] for name, awarding in delta_awards(submission).items()}


def thread_payload(submission: dict, awards: dict[str, float]) -> dict:
    start = submission["created_utc"]
    comments = [c for c in submission["comments"] if c.get("author") not in ("DeltaBot", None) and c.get("created_utc")]
    comments.sort(key=lambda c: c["created_utc"])
    index = {c["name"]: i for i, c in enumerate(comments)}
    nodes = []
    for c in comments:
        body = re.sub(r"\s+", " ", strip_quotes(c.get("body") or "")).strip()
        nodes.append({"p": index.get(c.get("parent_id"), -1), "t": round((c["created_utc"] - start) / 60, 1),
                      "op": int(c.get("author") == submission["author"]),
                      "d": None if c["name"] not in awards else round((awards[c["name"]] - start) / 60, 1),
                      "s": body[:180]})
    return {"title": html_unescape(submission["title"]), "n": len(nodes), "nodes": nodes}


def html_unescape(text: str) -> str:
    import html
    return html.unescape(text or "")


def scan_archive() -> tuple[list[dict], dict]:
    """One pass over the training archive: candidate threads for 4, per-day activity for 5,
    tree statistics and sampled discussions for the comment-tree view."""
    candidates, day_counts = [], Counter()
    tree_stats, forest_pool = new_tree_stats(), []
    comment_times = []          # (created_utc, submission index, is_op)
    submissions, delta_times = [], []
    for s_idx, s in enumerate(read_jsonlist(RAW / "all/train_period_data.jsonlist.bz2")):
        full_awards = delta_awards(s)
        awards = {name: a["created_utc"] for name, a in full_awards.items()}
        add_tree_stats(tree_stats, s, full_awards)
        if full_awards and 25 <= len(s["comments"]) <= 350 and zlib.crc32(s["name"].encode()) % 4 == 0:
            forest_pool.append(forest_payload(s, full_awards))
        submissions.append((s["created_utc"], html_unescape(s["title"])))
        for c in s["comments"]:
            if c.get("created_utc") and c.get("author") != "DeltaBot":
                comment_times.append((c["created_utc"], s_idx, int(c.get("author") == s["author"])))
                day_counts[int(c["created_utc"] // 86400)] += 1
        delta_times.extend((t, s_idx) for t in awards.values())
        n = len(s["comments"])
        op_replies = sum(c.get("author") == s["author"] for c in s["comments"])
        if awards and 90 <= n <= 240 and op_replies >= 8:
            candidates.append((s_idx, s, awards))
    return candidates, {"day_counts": day_counts, "comments": comment_times,
                        "submissions": submissions, "deltas": delta_times,
                        "tree_stats": tree_stats, "forest_pool": forest_pool}


def build_threads(candidates: list) -> None:
    payloads = [thread_payload(s, awards) for _, s, awards in candidates]
    usable = [t for t in payloads if topic_ok(t["title"]) and not is_sensitive(*(n["s"] for n in t["nodes"]))]
    rng = np.random.default_rng(SEED)
    picks = [usable[i] for i in sorted(rng.choice(len(usable), 5, replace=False))]
    for t in picks:
        for n in t["nodes"]:
            n["s"] = mask(n["s"])
    write_js("threads", {"threads": picks, "candidates": len(usable)})


def build_day(activity: dict) -> None:
    counts = activity["day_counts"]
    days = sorted(counts)
    busy = [d for d in days if counts[d] >= np.percentile(list(counts.values()), 90)]
    day = busy[len(busy) // 2]
    lo, hi = day * 86400, (day + 1) * 86400
    events = [(t, s, op) for t, s, op in activity["comments"] if lo <= t < hi]
    deltas = [(t, s) for t, s in activity["deltas"] if lo <= t < hi]
    active = sorted({s for _, s, _ in events} | {s for _, s in deltas})
    local = {s: i for i, s in enumerate(active)}
    posts = [{"t": round(activity["submissions"][s][0] - lo),
              "title": activity["submissions"][s][1] if topic_ok(activity["submissions"][s][1]) else None} for s in active]
    write_js("day", {
        "date": datetime.fromtimestamp(lo, timezone.utc).strftime("%Y-%m-%d"),
        "posts": posts,
        "events": sorted([[round(t - lo), local[s], op] for t, s, op in events]),
        "deltas": sorted([[round(t - lo), local[s]] for t, s in deltas]),
    })


# ---------------------------------------------------------------- comment trees (forest view)

def thread_comments(submission: dict) -> list[dict]:
    comments = [c for c in submission["comments"] if c.get("author") not in ("DeltaBot", None) and c.get("created_utc")]
    return sorted(comments, key=lambda c: c["created_utc"])


def chain_roots(comments: list[dict], post_name: str) -> dict[str, dict]:
    """Comment id -> the top-level comment its chain hangs from (comments with missing parents start a chain)."""
    by_name = {c["name"]: c for c in comments}
    roots: dict[str, dict] = {}
    def root_of(c: dict) -> dict:
        path = []
        while c["name"] not in roots and c.get("parent_id") in by_name and c.get("parent_id") != post_name:
            path.append(c)
            c = by_name[c["parent_id"]]
        top = roots.get(c["name"], c)
        for node in path + [c]:
            roots[node["name"]] = top
        return top
    for c in comments:
        root_of(c)
    return roots


def new_tree_stats() -> dict:
    return {"posts": 0, "deltas": 0, "op_before": Counter(), "starter_won": 0,
            "chains": defaultdict(lambda: [0, 0])}


def add_tree_stats(stats: dict, submission: dict, awards: dict[str, dict]) -> None:
    """Where deltas sit in the tree: OP replies above the winner, who won, and delta rate by OP engagement."""
    comments = thread_comments(submission)
    by_name = {c["name"]: c for c in comments}
    roots = chain_roots(comments, submission["name"])
    op = submission["author"]
    award_names = {a["name"] for a in awards.values()}
    stats["posts"] += 1
    for name in awards:
        winner = by_name.get(name)
        if winner is None:
            continue
        stats["deltas"] += 1
        above, up = 0, by_name.get(winner.get("parent_id"))
        while up is not None:
            above += up.get("author") == op
            up = by_name.get(up.get("parent_id"))
        stats["op_before"][min(above, 3)] += 1
        stats["starter_won"] += winner.get("author") == roots[name].get("author")
    # Per chain: OP replies that are not delta awards, and whether the chain produced a delta.
    chain_op, chain_delta = Counter(), set()
    for c in comments:
        top = roots[c["name"]]["name"]
        chain_op[top] += 0
        if c.get("author") == op and c["name"] not in award_names:
            chain_op[top] += 1
        if c["name"] in awards:
            chain_delta.add(top)
    for top, k in chain_op.items():
        bucket = stats["chains"][min(k, 5)]
        bucket[0] += 1
        bucket[1] += top in chain_delta


def forest_payload(submission: dict, awards: dict[str, dict]) -> dict:
    """One discussion as a tree. Node: [parent index or -1, role, delta flag, minutes after the post, snippet].
    Role 1 = OP, 2 = the person who started that chain, 0 = anyone else. Delta flag 1 = won, 2 = OP's award."""
    comments = thread_comments(submission)
    index = {c["name"]: i for i, c in enumerate(comments)}
    roots = chain_roots(comments, submission["name"])
    op, start = submission["author"], submission["created_utc"]
    award_names = {a["name"] for a in awards.values()}
    clean = lambda c: re.sub(r"[ \t]+", " ", html_unescape(strip_quotes(c.get("body") or ""))).strip()
    nodes, texts, paths = [], {}, []
    for c in comments:
        author = c.get("author")
        role = 1 if author == op else 2 if author == roots[c["name"]].get("author") and author != "[deleted]" else 0
        flag = 1 if c["name"] in awards else 2 if c["name"] in award_names else 0
        nodes.append([index.get(c.get("parent_id"), -1), role, flag, round((c["created_utc"] - start) / 60),
                      re.sub(r"\s+", " ", clean(c))[:110]])
    for name, awarding in awards.items():
        if name not in index:
            continue
        path, i = [], index[name]
        while i != -1:
            path.append(i)
            i = nodes[i][0]
        path = path[::-1] + ([index[awarding["name"]]] if awarding["name"] in index else [])
        for i in path:
            texts[str(i)] = mask(clean(comments[i])[:900])
        paths.append(path)
    return {"title": html_unescape(submission["title"]), "post": clean_text(submission.get("selftext") or "",
            drop_quotes=False, drop_edits=True)[:600], "nodes": nodes, "paths": paths, "texts": texts}


def build_forest(activity: dict) -> None:
    pool = [t for t in activity["forest_pool"]
            if topic_ok(t["title"], t["post"]) and is_clean(*t["texts"].values()) and not is_sensitive(*(n[4] for n in t["nodes"]))]
    for t in pool:
        for n in t["nodes"]:
            n[4] = mask(n[4])
    rng = np.random.default_rng(SEED + 3)
    sample = [pool[i] for i in sorted(rng.choice(len(pool), min(140, len(pool)), replace=False))]
    st = activity["tree_stats"]
    write_js("forest", {
        "threads": sample, "pool": len(pool), "posts": st["posts"], "deltas": st["deltas"],
        "op_before": [st["op_before"][k] for k in range(4)], "starter_won": st["starter_won"],
        "chains": [{"op_replies": k, "chains": n, "with_delta": d} for k, (n, d) in sorted(st["chains"].items())],
    })


# ---------------------------------------------------------------- guess the winner (game)

def game_round(p: dict, model: LogisticRegression, scale: np.ndarray) -> dict:
    diff = diff_matrix([p]) / scale
    return {"title": p["op_title"], "op": mask(clean_text(p["op_text"], drop_quotes=False, drop_edits=True)[:1500]),
            "win": mask(p["win"]["body"]), "lose": mask(p["lose"]["body"]),
            "win_words": p["win"]["words"], "lose_words": p["lose"]["words"],
            "model_win": round(float(1 / (1 + np.exp(-model.decision_function(diff)[0]))), 3)}


def longer_win_rate(pairs: list[dict]) -> float:
    """Share of pairs with different lengths that the longer reply won."""
    untied = [p for p in pairs if p["win"]["words"] != p["lose"]["words"]]
    return round(sum(p["win"]["words"] > p["lose"]["words"] for p in untied) / len(untied), 4)


def build_game(train: list[dict], heldout: list[dict]) -> None:
    """Held-out pairs only, so the model's picks are out-of-sample."""
    model, scale = fit_pairwise(diff_matrix(train))
    usable = [p for p in heldout if 40 <= p["win"]["words"] <= 350 and 40 <= p["lose"]["words"] <= 350
              and p["win"]["words"] != p["lose"]["words"] and len(p["op_text"]) < 3000 and shown_pair_is_clean(p)]
    close = [p for p in usable if abs(p["win"]["words"] - p["lose"]["words"]) <= 30]
    within_30 = [p for p in heldout if abs(p["win"]["words"] - p["lose"]["words"]) <= 30]
    rng = np.random.default_rng(SEED + 2)
    pick = lambda pool, n: [pool[i] for i in sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))]
    write_js("game", {"any": [game_round(p, model, scale) for p in pick(usable, 60)],
                      "close": [game_round(p, model, scale) for p in pick(close, 60)],
                      "pool_any": len(usable), "pool_close": len(close),
                      "rate_any": longer_win_rate(heldout), "pairs_any": len(heldout),
                      "rate_close": longer_win_rate(within_30), "pairs_close": len(within_30)})


# ---------------------------------------------------------------- main

def main() -> None:
    print("Loading pairs...")
    created = op_creation_times()
    train, heldout = load_pairs("train", created), load_pairs("heldout", created)
    print(f"  {len(train)} training pairs, {len(heldout)} held-out pairs")
    print("Topics...")
    topic_of, xy, topics = topic_map(train)
    build_dots(train, topic_of, xy, topics)
    build_write(train, heldout)
    build_game(train, heldout)
    build_xray(train, heldout)
    print("Scanning the full training archive (about a minute)...")
    candidates, activity = scan_archive()
    build_threads(candidates)
    build_day(activity)
    build_forest(activity)


if __name__ == "__main__":
    main()
