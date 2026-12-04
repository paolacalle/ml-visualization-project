# Latent vs. interpretable features

Plan: [plan.md](plan.md). Status: steps 1 (feature library) and 2 (frozen embeddings) built.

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
