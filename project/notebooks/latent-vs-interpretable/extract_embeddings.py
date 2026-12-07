"""Frozen LLM embeddings (step 2 of plan.md): mean-pooled hidden states at several layers, per comment.

Text is the same cleaned text the interpretable features see (features.clean_comment: '>' quotes and delta marks
removed), truncated to --max-tokens. Comments are batched by length under a token budget. For each chosen layer
the hidden states are averaged over the comment's tokens (padding excluded; position 0 optionally excluded, since
it carries the attention-sink "massive activations"). The model runs in bfloat16 on MPS; outputs are float16.

Outputs (project/data/processed/cmv-embeddings/<model-tag>/):
    layer_XX.npy     float16 [n_comments, hidden], row i = index.parquet row i
    index.parquet    row, comment_id, n_tokens, truncated, text_sha1
    run.json         model, revision, layers, pooling, max_tokens, timings
    shards/          partial results while running (resumable; removed when the run completes)

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/extract_embeddings.py --limit 200   # timing test
    .venv/bin/python project/notebooks/latent-vs-interpretable/extract_embeddings.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interpretable-features"))
sys.path.insert(0, str(HERE))
from build_features import FEATURES_PATH, load_text  # noqa: E402
from features import clean_comment  # noqa: E402

EMB_ROOT = FEATURES_PATH.parents[2] / "cmv-embeddings"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"


def even_layers(n_layers: int, k: int) -> list[int]:
    """k evenly spaced layer indices in 1..n_layers, always including the last."""
    return sorted({round(n_layers * (i + 1) / k) for i in range(k)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--n-layers", type=int, default=7, help="how many evenly spaced layers to keep")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch-tokens", type=int, default=8192, help="padded tokens per batch")
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--keep-first-token", action="store_true", help="include position 0 in the mean")
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="first N comments (timing test -> <tag>-smoke/)")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tag = args.model.split("/")[-1].lower() + ("-smoke" if args.limit else "")
    out = EMB_ROOT / tag
    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_parquet(FEATURES_PATH, columns=["comment_id", "n_words"])
    ids = base.loc[base["n_words"] > args.min_words, "comment_id"].tolist()
    if args.limit:
        ids = ids[:args.limit]
    bodies = load_text(ids)
    texts = [clean_comment(bodies.get(c)) for c in ids]

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    t0 = time.time()
    model = AutoModel.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).eval().to(dev)
    revision = getattr(model.config, "_commit_hash", None) or args.revision
    layers = even_layers(model.config.num_hidden_layers, args.n_layers)
    print(f"{len(ids):,} comments, {args.model} ({model.config.num_hidden_layers} layers, "
          f"hidden {model.config.hidden_size}) on {dev}; layers {layers}; load {time.time() - t0:.0f}s", flush=True)

    enc = tok(texts, add_special_tokens=False, truncation=True, max_length=args.max_tokens)["input_ids"]
    n_tok = np.array([len(e) for e in enc])
    full_len = np.array([len(e) for e in tok(texts, add_special_tokens=False)["input_ids"]])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    skip = 0 if args.keep_first_token else 1

    t_run, n_done_tokens = time.time(), 0
    for s0 in range(0, len(ids), args.shard_size):
        path = shard_dir / f"shard_{s0:06d}.npz"
        if path.exists():
            continue
        rows = np.arange(s0, min(s0 + args.shard_size, len(ids)))
        pooled = {L: np.zeros((len(rows), model.config.hidden_size), dtype=np.float16) for L in layers}
        order = rows[np.argsort(n_tok[rows])[::-1]]  # longest first: OOM shows up immediately
        i = 0
        while i < len(order):
            longest = n_tok[order[i]]
            bs = max(1, args.batch_tokens // max(longest, 1))
            batch = order[i:i + bs]
            ids_t = torch.full((len(batch), longest), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), longest), dtype=torch.long)
            for j, r in enumerate(batch):
                ids_t[j, :n_tok[r]] = torch.tensor(enc[r])
                mask[j, :n_tok[r]] = 1
            with torch.inference_mode():
                hs = model(input_ids=ids_t.to(dev), attention_mask=mask.to(dev), output_hidden_states=True).hidden_states
                pool_mask = mask.clone()
                pool_mask[:, :skip] = 0
                m = pool_mask.to(dev).unsqueeze(-1).float()
                denom = m.sum(1).clamp(min=1)
                for L in layers:
                    pooled[L][batch - s0] = (hs[L].float() * m).sum(1).div(denom).cpu().numpy().astype(np.float16)
            n_done_tokens += int(mask.sum())
            i += bs
        np.savez(path, **{f"L{L}": a for L, a in pooled.items()})
        el = time.time() - t_run
        print(f"  {rows[-1] + 1:,}/{len(ids):,}  {n_done_tokens / el:,.0f} tok/s  {el / 60:.1f} min", flush=True)
    elapsed = time.time() - t_run

    shards = sorted(shard_dir.glob("shard_*.npz"))
    loaded = [np.load(p) for p in shards]
    for L in layers:
        arr = np.concatenate([z[f"L{L}"] for z in loaded])
        assert arr.shape[0] == len(ids) and np.isfinite(arr).all(), f"layer {L}: bad shape or non-finite values"
        np.save(out / f"layer_{L:02d}.npy", arr)
    pd.DataFrame({
        "row": np.arange(len(ids)), "comment_id": ids, "n_tokens": n_tok, "truncated": full_len > args.max_tokens,
        "text_sha1": [hashlib.sha1(t.encode()).hexdigest() for t in texts],
    }).to_parquet(out / "index.parquet", index=False)
    (out / "run.json").write_text(json.dumps({
        "model": args.model, "revision": revision, "layers": layers, "dtype": "bfloat16 compute, float16 saved",
        "pooling": f"mean over tokens{'' if skip == 0 else ' excluding position 0'}, padding excluded",
        "max_tokens": args.max_tokens, "min_words": args.min_words, "n_comments": len(ids),
        "total_tokens": int(n_tok.sum()), "truncated_frac": float((full_len > args.max_tokens).mean()),
        "seconds_this_run": round(elapsed, 1), "device": dev,
    }, indent=2))
    shutil.rmtree(shard_dir)
    print(f"wrote {out}: {len(layers)} layers x {len(ids):,}; {n_tok.sum():,} tokens, "
          f"{(full_len > args.max_tokens).mean():.1%} truncated; {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
