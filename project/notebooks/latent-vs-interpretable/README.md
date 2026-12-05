# Latent vs. interpretable features

Plan: [plan.md](plan.md). Status: steps 1-3 built; step 4c (delta prediction comparison) done.

## Step 1: interpretable feature library

```bash
# from the repo root; extra dependency: pip install -r project/notebooks/latent-vs-interpretable/requirements.txt
.venv/bin/python project/notebooks/latent-vs-interpretable/model_features.py --limit 200   # timing test
.venv/bin/python project/notebooks/latent-vs-interpretable/model_features.py               # ~35 min on an M4 (MPS)
.venv/bin/python project/notebooks/latent-vs-interpretable/build_features.py               # ~2 min, merges everything
```

Outputs in `project/data/processed/cmv-features/matched-5/`:

- `library.parquet`: one row per matched-5 comment (41k), keyed by `comment_id`, with `post_id`, `split`, labels,
  confounds (`n_words`, `hours_since_post`, `depth`, `score`) and every feature as a raw value (no scaling).
- `library_registry.csv`: name, group, source, cost (`cheap` / `model`), subset (`all` / `>100w`), description.
- `model_<extractor>.parquet`: raw outputs of the model-based extractors.

| Group(s) | Source | Features |
|---|---|---|
| length, time, source, style, evidence, hedging, analogy, moral, fallacy | the 20 logreg features (`interpretable-features/`) | same definitions as `train_logreg.build_matrix` |
| interaction, stance, quoting, formatting, tone, politeness | `lexical.py` (regex) | questions, you / I / we, negation, `>` quotes, inline quotes, paragraphs, lists, emphasis, caps, courtesy markers |
| sentiment | VADER | whole-comment scores and per-sentence summaries (the whole-comment compound saturates on long text) |
| politeness | Intel/polite-guard | `polite_score`, `p_impolite` |
| toxicity | unitary/toxic-bert | `tox_toxic`, `tox_insult`, `tox_obscene`, `tox_identity_attack` |
| rhetoric | zero-shot NLI (deberta-v3-base-zeroshot-v2.0) | `rhet_ethos`, `rhet_pathos`, `rhet_logos` |

Model features cover only comments with more than 100 words (NaN elsewhere). Each comment is split into
sentence-aligned chunks of up to 200 words, and the comment's score is the word-weighted mean over its chunks.

**Caveats**
- **polite-guard is out of domain.** It rates plain argumentative prose and polite disagreement as impolite
  (mean P(impolite) is about 0.8 here; a neutral sentence about currency trading scored 0.86). Prefer
  `courtesy_rate` and treat `polite_score` as noisy.
- The rhetoric (ethos / pathos / logos) scores come from an unvalidated zero-shot model, so treat them as rough proxies.
- Most count features scale with length, so apply the step 3 controls before reading anything into them.

## Step 2: frozen LLM embeddings

```bash
.venv/bin/python project/notebooks/latent-vs-interpretable/extract_embeddings.py --limit 200   # timing test
.venv/bin/python project/notebooks/latent-vs-interpretable/extract_embeddings.py               # ~45-85 min (MPS)
.venv/bin/python project/notebooks/latent-vs-interpretable/check_embeddings.py                 # alignment + probes
```

Qwen2.5-1.5B (base), bfloat16 on MPS, same cleaned text as the features, truncated at 512 tokens (10.4% of the
17,310 comments over 100 words are cut). For layers 4, 8, ..., 28 the hidden states are averaged over each comment's tokens
**excluding position 0**: its activation is ~300x the typical token's in layers 4-24 (attention sink), so including
it would make the mean mostly a function of 1/n_tokens, i.e. length. Output in
`project/data/processed/cmv-embeddings/qwen2.5-1.5b/` (`layer_XX.npy` float16, `index.parquet` with `comment_id`,
`n_tokens`, `truncated`, `text_sha1`; `run.json`). Resumable via `shards/`.

Checks (`results/embedding_checks_qwen2.5-1.5b.csv`): all rows join to the library, 0 text-hash mismatches,
all finite. Raw embeddings predict log length with R^2 0.60-0.87 (peak layer 16) and delta with AUC 0.64-0.66,
vs 0.645 for the 20 features without time (time is not in the text) and 0.637 for length alone. Step 3 controls are needed
before reading anything into this.

## Step 3: confound controls

```bash
.venv/bin/python project/notebooks/latent-vs-interpretable/check_controls.py   # ~30 min if the machine stays awake
```

`controls.py` applies one of three variants to any matrix (features or embeddings): `raw`; `within` (minus the post
mean); `within_resid` (also residualized on within-post-centered splines of log words, log tokens, log hours since
post, and depth dummies 0..5+; coefficients fit on train folds only). Comment score is not a confound (it is counted
after the discussion and is partly an outcome). Sample: 16,696 comments over 100 words in the 3,999 posts with >= 2 such
comments; same rows for every variant.

**Confound probes on embeddings** (`results/control_checks_confounds.csv`, out-of-fold R^2 for log words):
linear 0.74-0.92 raw, 0.000 after `within_resid` (by construction). Nonlinear (boosting on 50 PCs) falls from
0.37-0.81 to 0.015-0.105 (highest at layer 4). So some length information survives in nonlinear form. Linear probes
cannot use it (their score is uncorrelated with any spline of length), but nonlinear views (UMAP, the fine-tuned
model) can. Time since post is barely in the text (R^2 ~0.05 raw); depth ~0.2 raw (replies read differently).

**Feature-only delta baselines** (`results/control_checks_delta_features.csv`, L2 logistic, 95% post-bootstrap CIs):

| Features | raw | within | within_resid |
|---|---|---|---|
| 20 logreg features | 0.706 [0.697, 0.716] | 0.721 [0.711, 0.731] | 0.531 [0.520, 0.541] |
| 19 without time | 0.646 | 0.659 | 0.531 |
| length only | 0.637 | 0.653 | n/a |
| 57-feature library | 0.709 [0.699, 0.718] | 0.724 [0.714, 0.734] | 0.546 [0.535, 0.555] |

Within-post AUC (only pairs in the same post) is within 0.015 of the pooled AUC throughout. Once length, time and depth
are removed from *every* feature (not just dropped as columns), the interpretable features keep only a small delta
signal. That residual is lower than the 0.566 of the earlier refit without length and time, whose other features
still carried length.

## Step 4c: delta prediction, features vs. embedding vs. both

```bash
.venv/bin/python project/notebooks/latent-vs-interpretable/compare_delta.py                       # 57-feature library
.venv/bin/python project/notebooks/latent-vs-interpretable/compare_delta.py --features logreg20   # ~20 min each
```

Same sample, folds and controls as step 3. Every model is ridge (RidgeCV) on standardized inputs; "both" stacks the
inner-CV scores of the feature and embedding models with a 2-input logistic regression. 1,000 post-clustered
bootstrap resamples, paired for the gains. Results: `results/delta_comparison_{library,logreg20}.csv`.

Pooled AUC, 57-feature library vs. the best layer (20). Gains are vs. features, with 95% CIs:

| Variant | Features | Embedding L20 | Both | Both - features |
|---|---|---|---|---|
| raw | 0.708 | 0.669 | 0.712 | +0.004 [+0.002, +0.006] |
| within | 0.724 | 0.679 | 0.728 | +0.005 [+0.002, +0.007] |
| within_resid | 0.546 | 0.577 | 0.578 | **+0.032 [+0.022, +0.042]** |

- Without controls, the features win (they include time since post, which is not in the text), and the embedding
  adds almost nothing (+0.000 to +0.006 at every layer).
- With length, time and depth removed, every layer beats the features: gains of +0.016 to +0.032 over the library
  and +0.029 to +0.046 over the 20 logreg features, all with CIs above 0. Middle layers (12-20) do best.
- In within_resid, "both" is about equal to the embedding alone (within 0.003): the features' residual signal is
  already contained in the embedding, and the embedding holds extra signal the features miss.
- Within-post AUC gains match the pooled gains (within 0.005), so the gain is not driven by differences between posts.
