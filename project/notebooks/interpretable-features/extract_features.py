"""Extract simple interpretable features for CMV comments.

Input: a sample parquet with comment_id, post_id, created_utc and labels (default: the
fallacy pipeline's matched sample, so the output joins directly with the fallacy scores).
Text comes from TextStore parquet; the original post's time comes from the raw archive
(cached after the first run).

Output: project/data/processed/cmv-features/<run>/features.parquet, one row per comment:
    comment_id, post_id, split, got_delta_op, got_delta_any, <features.FEATURE_NAMES>, hours_since_post

Usage (repo root):
    .venv/bin/python project/notebooks/interpretable-features/extract_features.py --limit 200
    .venv/bin/python project/notebooks/interpretable-features/extract_features.py
"""

from __future__ import annotations

import argparse
import bz2
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_NAMES, extract  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
PROC = REPO_ROOT / "project" / "data" / "processed"
SAMPLE_PATH = PROC / "cmv-fallacy" / "matched-5" / "sample.parquet"
TEXT_DIR = PROC / "cmv-text" / "v1" / "comments"
RAW_DIR = REPO_ROOT / "project" / "data" / "raw" / "all"
POST_TIMES = PROC / "cmv-features" / "post_times.parquet"
OUT_ROOT = PROC / "cmv-features"


def load_post_times(path: Path = POST_TIMES) -> pd.Series:
    """post_id (t3_...) -> created_utc, cached from the raw archive (~40 s first time)."""
    if path.exists():
        df = pd.read_parquet(path)
    else:
        rows = []
        for split in ("train", "heldout"):
            raw = RAW_DIR / f"{split}_period_data.jsonlist.bz2"
            print(f"reading post times from {raw.name} ...", flush=True)
            with bz2.open(raw, "rt", encoding="utf-8") as f:
                for line in f:
                    p = json.loads(line)
                    rows.append((p["name"], p["created_utc"]))
        df = pd.DataFrame(rows, columns=["post_id", "post_created_utc"])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    return df.set_index("post_id")["post_created_utc"]


def load_text(comment_ids: list[str]) -> dict[str, str]:
    dataset = ds.dataset(TEXT_DIR, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["comment_id", "body"],
                             filter=pc.field("comment_id").isin(comment_ids))
    return dict(zip(table["comment_id"].to_pylist(), table["body"].to_pylist()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=Path, default=SAMPLE_PATH)
    p.add_argument("--run-name", default="matched-5")
    p.add_argument("--limit", type=int, default=0, help="only the first N comments (smoke test)")
    p.add_argument("--chunk-size", type=int, default=20000)
    args = p.parse_args()

    sample = pd.read_parquet(args.sample)
    if args.limit:
        sample = sample.head(args.limit)
    post_times = load_post_times()
    print(f"{len(sample):,} comments from {sample['post_id'].nunique():,} posts", flush=True)

    frames = []
    for start in range(0, len(sample), args.chunk_size):
        part = sample.iloc[start:start + args.chunk_size]
        bodies = load_text(part["comment_id"].tolist())
        feats = pd.DataFrame([extract(bodies.get(cid)) for cid in part["comment_id"]],
                             index=part.index, columns=FEATURE_NAMES)
        frames.append(feats)
        print(f"  {min(start + args.chunk_size, len(sample)):,}/{len(sample):,}", flush=True)

    out = sample[["comment_id", "post_id", "split", "got_delta_op", "got_delta_any"]].copy()
    out = pd.concat([out, pd.concat(frames)], axis=1)
    # Time since the original post; negative values are clock skew, clamp to 0.
    delta = sample["created_utc"] - sample["post_id"].map(post_times)
    out["hours_since_post"] = (delta / 3600.0).clip(lower=0)
    out["log_hours_since_post"] = np.log1p(out["hours_since_post"])

    out_dir = OUT_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("features_smoke.parquet" if args.limit else "features.parquet")
    out.to_parquet(path, index=False)
    print(f"wrote {path} {out.shape}")
    print(out.drop(columns=["comment_id", "post_id", "split"]).describe().T[["mean", "50%", "max"]].round(2))
    print("missing post time:", int(out["hours_since_post"].isna().sum()))


if __name__ == "__main__":
    main()
