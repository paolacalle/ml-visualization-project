# Latent vs. interpretable features

Plan: [plan.md](plan.md). Status: step 1 (feature library) built.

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
