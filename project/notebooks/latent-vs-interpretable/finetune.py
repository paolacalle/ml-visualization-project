"""Step 5 of plan.md: LoRA fine-tune Qwen2.5-1.5B to predict delta, then re-extract representations.

Same sample, folds (5-fold grouped by post) and cleaned text as steps 2-4. For each requested outer fold:
    * train on the fold's train rows (5% of its train posts held out to monitor validation AUC), 1 epoch by default
    * model: base Qwen in bfloat16 + LoRA adapters (fp32) on attention and MLP projections + a linear head on the
      same pooling as the frozen embeddings (mean of the last layer over tokens, position 0 excluded)
    * loss: BCE with pos_weight = n_neg / n_pos; AdamW, linear warmup (5%) then linear decay
    * then embed ONLY the fold's held-out test comments with the fine-tuned model (same 7 layers and pooling as
      extract_embeddings.py) and save the head's logit. A comment's fine-tuned representation therefore always comes
      from a model that never saw it. Different folds give different models whose spaces are not aligned, so step-4
      analyses of these must be run within a fold.

Outputs:
    project/data/processed/cmv-embeddings/<tag>-ft/fold<k>/  layer_XX.npy, index.parquet (comment_id, n_tokens,
                                                              logit, label), train_log.csv, run.json
    project/data/models/latent-ft/<tag>/fold<k>/             LoRA adapter + head weights

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/finetune.py --timing-steps 30   # speed test, no output
    .venv/bin/python project/notebooks/latent-vs-interpretable/finetune.py --folds 0           # one fold
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_features import load_text  # noqa: E402
from check_controls import folds, load_sample  # noqa: E402
from extract_embeddings import EMB_ROOT, even_layers  # noqa: E402
from features import clean_comment  # noqa: E402

MODELS = EMB_ROOT.parents[1] / "models" / "latent-ft"


def batches_by_length(rows: np.ndarray, n_tok: np.ndarray, batch_tokens: int, rng, shuffle: bool):
    """Group rows of similar length into batches of <= batch_tokens padded tokens; batch order shuffled."""
    order = rows[np.argsort(n_tok[rows] + (rng.random(len(rows)) * 8 if shuffle else 0))]
    out, cur, longest = [], [], 0
    for r in order:
        L = max(longest, n_tok[r])
        if cur and L * (len(cur) + 1) > batch_tokens:
            out.append(np.array(cur))
            cur, L = [], n_tok[r]
        cur.append(r)
        longest = L
    if cur:
        out.append(np.array(cur))
    if shuffle:
        rng.shuffle(out)
    return out


class Classifier(torch.nn.Module):
    def __init__(self, base, hidden: int, skip_first: bool = True):
        super().__init__()
        self.base, self.skip = base, int(skip_first)
        self.head = torch.nn.Linear(hidden, 1)

    def pool(self, h, mask):
        m = mask.clone()
        m[:, :self.skip] = 0
        m = m.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids, mask, layers=None):
        out = self.base(input_ids=ids, attention_mask=mask, output_hidden_states=layers is not None)
        logit = self.head(self.pool(out.last_hidden_state, mask).float()).squeeze(-1)
        if layers is None:
            return logit
        return logit, {L: self.pool(out.hidden_states[L].float(), mask) for L in layers}


def collate(enc, batch, pad_id, dev):
    longest = max(len(enc[r]) for r in batch)
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.long)
    for j, r in enumerate(batch):
        ids[j, :len(enc[r])] = torch.tensor(enc[r])
        mask[j, :len(enc[r])] = 1
    return ids.to(dev), mask.to(dev)


@torch.inference_mode()
def predict(model, enc, rows, n_tok, pad_id, dev, batch_tokens, layers=None):
    model.eval()
    logits = np.zeros(len(rows), dtype=np.float32)
    pooled = {L: np.zeros((len(rows), model.head.in_features), dtype=np.float16) for L in (layers or [])}
    pos = {r: i for i, r in enumerate(rows)}
    for b in batches_by_length(rows, n_tok, batch_tokens, None, shuffle=False):
        ids, mask = collate(enc, b, pad_id, dev)
        idx = [pos[r] for r in b]
        if layers:
            lg, hs = model(ids, mask, layers)
            for L in layers:
                pooled[L][idx] = hs[L].cpu().numpy().astype(np.float16)
        else:
            lg = model(ids, mask)
        logits[idx] = lg.float().cpu().numpy()
    model.train()
    return logits, pooled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--batch-tokens", type=int, default=4096, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--n-layers", type=int, default=7)
    ap.add_argument("--timing-steps", type=int, default=0, help="run this many micro-batches, report speed, exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tag = args.model.split("/")[-1].lower()

    df, _ = load_sample(tag)
    cv = folds(df)
    y = df["got_delta_op"].astype(int).to_numpy()
    groups = df["post_id"].to_numpy()
    bodies = load_text(df["comment_id"].tolist())
    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [clean_comment(bodies.get(c)) for c in df["comment_id"]]
    enc = tok(texts, add_special_tokens=False, truncation=True, max_length=args.max_tokens)["input_ids"]
    n_tok = np.array([len(e) for e in enc])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    for k in args.folds:
        rng = np.random.default_rng(args.seed + k)
        tr_all, te = cv[k]
        tr_posts = np.unique(groups[tr_all])
        val_posts = set(rng.choice(tr_posts, max(1, len(tr_posts) // 20), replace=False))
        is_val = np.array([g in val_posts for g in groups[tr_all]])
        tr, va = tr_all[~is_val], tr_all[is_val]

        base = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        layers = even_layers(base.config.num_hidden_layers, args.n_layers)
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        base = get_peft_model(base, lcfg)
        model = Classifier(base, base.config.hidden_size).to(dev)
        model.head.float()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")], "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=0.01)
        pos_weight = torch.tensor(float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())), dtype=torch.float32, device=dev)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        n_epochs = math.ceil(args.epochs)
        plan = [b for e in range(n_epochs) for b in batches_by_length(tr, n_tok, args.batch_tokens, rng, True)]
        plan = plan[:int(len(plan) * args.epochs / n_epochs)]
        if args.timing_steps:
            plan = [plan[i] for i in rng.choice(len(plan), args.timing_steps, replace=False)]
        total_steps = math.ceil(len(plan) / args.accum)
        warm = max(1, int(0.05 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total_steps - s) / max(1, total_steps - warm)))
        print(f"fold {k}: train {len(tr):,} / val {len(va):,} / test {len(te):,} comments; {len(plan):,} micro-batches, "
              f"{total_steps:,} optimizer steps; {n_train / 1e6:.1f}M trainable params; on {dev}", flush=True)

        model.train()
        log, t0, seen_tok, run_loss = [], time.time(), 0, []
        val_every = max(1, total_steps // 4)
        for i, b in enumerate(plan):
            ids, mask = collate(enc, b, pad_id, dev)
            loss = loss_fn(model(ids, mask), torch.tensor(y[b], dtype=torch.float32, device=dev)) / args.accum
            loss.backward()
            run_loss.append(loss.item() * args.accum)
            seen_tok += int(mask.sum())
            if (i + 1) % args.accum == 0 or i == len(plan) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step = (i + 1 + args.accum - 1) // args.accum
                el = time.time() - t0
                if step % 20 == 0 or i == len(plan) - 1:
                    rate = seen_tok / el
                    left = (n_tok[tr].sum() * args.epochs - seen_tok) / rate
                    row = {"step": step, "loss": float(np.mean(run_loss[-20 * args.accum:])), "tok_per_s": rate,
                           "minutes": el / 60}
                    if not args.timing_steps and (step % val_every == 0 or i == len(plan) - 1):
                        vl, _ = predict(model, enc, va, n_tok, pad_id, dev, args.batch_tokens * 2)
                        row["val_auc"] = roc_auc_score(y[va], vl)
                    log.append(row)
                    print(f"  step {step}/{total_steps}  loss {row['loss']:.4f}  {rate:,.0f} tok/s  {el / 60:.1f} min"
                          + (f"  val AUC {row['val_auc']:.3f}" if "val_auc" in row else "")
                          + ("" if args.timing_steps else f"  (~{left / 60:.0f} min left)"), flush=True)
        if args.timing_steps:
            rate = seen_tok / (time.time() - t0)
            epoch_tok = n_tok[tr].sum()
            print(f"\nTIMING: {rate:,.0f} train tok/s at max_tokens={args.max_tokens}. One epoch on one fold "
                  f"({epoch_tok / 1e6:.2f}M tokens) ~{epoch_tok / rate / 3600:.1f} h; plus test-fold embedding "
                  f"({n_tok[te].sum() / 1e6:.2f}M tokens).")
            return

        t1 = time.time()
        logit, pooled = predict(model, enc, te, n_tok, pad_id, dev, args.batch_tokens * 2, layers)
        auc = roc_auc_score(y[te], logit)
        out = EMB_ROOT / f"{tag}-ft" / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        for L, a in pooled.items():
            assert np.isfinite(a).all(), f"layer {L}: non-finite values"
            np.save(out / f"layer_{L:02d}.npy", a)
        pd.DataFrame({"comment_id": df["comment_id"].to_numpy()[te], "sample_row": te, "n_tokens": n_tok[te],
                      "logit": logit, "label": y[te]}).to_parquet(out / "index.parquet", index=False)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        (out / "run.json").write_text(json.dumps({
            "model": args.model, "fold": k, "layers": layers, "max_tokens": args.max_tokens, "epochs": args.epochs,
            "lr": args.lr, "head_lr": args.head_lr, "lora_r": args.lora_r, "batch_tokens": args.batch_tokens,
            "accum": args.accum, "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "test_auc_raw": auc, "train_minutes": round((t1 - t0) / 60, 1),
            "embed_minutes": round((time.time() - t1) / 60, 1)}, indent=2))
        mdir = MODELS / tag / f"fold{k}"
        model.base.save_pretrained(mdir)
        torch.save(model.head.state_dict(), mdir / "head.pt")
        print(f"fold {k}: test AUC (raw, no controls) {auc:.3f}; wrote {out}", flush=True)
        del model, base, opt
        torch.mps.empty_cache() if dev == "mps" else None


if __name__ == "__main__":
    main()
