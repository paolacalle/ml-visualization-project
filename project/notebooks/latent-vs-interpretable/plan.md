# Latent vs. interpretable features (exploratory)

**Question:** how much of what an LLM represents about a CMV comment is explained by interpretable features,
and what does it capture that they miss? Exploratory: we want to see the relationship, not just a score.

Sample: the matched-5 comments (41k; ~17k with >100 words), so everything joins to the existing
`cmv-features/matched-5/features.parquet` and fallacy scores by `comment_id`.
Hardware: M4 MacBook, 24 GB (PyTorch MPS). Models stay at ~0.5-3B params.

## 1. Interpretable feature library
- Reuse the 20 features in `interpretable-features/` (length, time, source, word/sentence length, hedges, analogy,
  numbers, years, moral words, 8 fallacy types).
- Add cheap lexical/structural features: question marks, second person ("you"), first person, quote use, formatting
  (lists, paragraphs), negation, sentiment (VADER).
- Add model-based features (small local models, MPS): politeness, ethos/pathos/logos (zero-shot or small classifier), toxicity.
- Output: one table, `comment_id` -> features, with a registry (name, group, how computed, cost).
- Cap the model-based passes at the >100-word subset first.

## 2. Frozen LLM embeddings
- Model: small open LLM (start with Qwen2.5-1.5B or Llama-3.2-1B; fall back to 0.5B if slow). fp16 on MPS.
- Per comment (truncate to 512 tokens): mean-pooled hidden states at ~6 layers (evenly spaced, incl. last), saved as npy float16.
- Record n_tokens and a hash of the text alongside, for alignment checks.

## 3. Confound control (applied on both sides before any comparison)
Confounds: length (words, tokens), time since post, post identity (topic), comment depth/score if available.
- **Within-post centering:** subtract the post mean from features and embeddings (removes topic and post effects).
- **Partialling out length/time:** regress each feature and each embedding dimension on length/time (splines) and keep residuals.
- Report every result in three variants: raw, within-post, within-post + length/time residualized.
- Sanity check: embedding -> n_words probe should be near zero after control.
- CV grouped by post everywhere.

## 4. Comparisons
a. **Probes:** predict each interpretable feature from the embedding, per layer (ridge; R^2 or AUC). Result: feature x layer matrix.
b. **Reverse:** how much embedding variance do the features explain (ridge R^2 / CCA)? Which embedding PCs are explained, which are not?
c. **Delta prediction:** features only, embedding only, both; ROC-AUC under each control variant.
   The gain of "both" over "features" shows what the features miss. Compare to the existing logreg (AUC 0.705; 0.566 w/o length+time).
d. **Unsupervised view:** PCA / UMAP of embeddings, label each top PC with its best-predicting features, look for clusters and
   their delta rate.

## 5. Fine-tuned model
- LoRA fine-tune the same LLM (classification head on the pooled last layer) for delta/no delta, grouped by post, on the >100-word subset.
- Re-extract the pre-head representation; repeat 4a-4d.
- Compare frozen vs. fine-tuned: which interpretable features become more/less decodable after learning delta?
- Budget check first (tokens/sec on MPS); drop to 0.5B or fewer examples if needed.

## 6. Visualization
- Feature x layer probe-R^2 heatmap (frozen vs. fine-tuned, control variants toggle).
- 2D embedding view coloured by a chosen feature / delta / fine-tuned score.
- "Unexplained" view: comments where the embedding predicts delta but the features do not (click through to text).
- Same report style as `interpretable-features/figures/logreg_report.html`.

## Risks
- Embeddings encode topic and length; controls in step 3 are the point, so verify they work before trusting results.
- Many features x layers x variants means many comparisons: report effect sizes with post-clustered bootstrap CIs, not p-values.
- Model-based extractors are noisy; treat low probe R^2 for them as ambiguous (feature noise vs. not represented).
- MPS fine-tuning may be slow; step 5 is gated on a timing test.

## Order of work
1) feature library 2) embeddings + alignment checks 3) controls 4) comparisons 5) fine-tune 6) viz.
