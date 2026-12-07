# Interpretable text features

Simple, transparent features for the interpretable delta classifier
(CMV comment -> features -> interpretable model -> delta or not).

## Run

```bash
# from the repo root; needs cmv-text, the raw archive, and the fallacy matched-5 sample
.venv/bin/python project/notebooks/interpretable-features/extract_features.py --limit 200   # smoke test
.venv/bin/python project/notebooks/interpretable-features/extract_features.py               # ~1 min
```

Output: `project/data/processed/cmv-features/matched-5/features.parquet`, one row per
comment, keyed by `comment_id` (joins to the fallacy scores). The first run caches the
original posts' timestamps in `cmv-features/post_times.parquet`.

## Features

| Feature | Columns | How |
|---|---|---|
| Length | `n_words`, `n_chars` | words/characters outside quotes and URLs |
| Numbers / statistics | `n_numbers`, `number_rate`, `has_number` | digits, `%`, `$1,000`, `3rd`, and quantity words ("million"), **excluding years** |
| Years | `n_years`, `year_rate` | standalone 1500-2099 (decades like "1990s" are not counted) |
| Sources / references | `n_urls`, `has_url`, `n_source_phrases`, `has_source` | links (bare or markdown) and citation phrases ("according to", "a study", "source:") |
| Time since post | `hours_since_post`, `log_hours_since_post` | comment time minus original post time, clamped at 0 |
| Avg word length | `avg_word_len` | mean characters per word |
| Avg sentence length | `avg_sent_len` | mean words per sentence |
| Hedges | `n_hedges`, `hedge_rate` | concessions, exceptions and epistemic hedges ("although", "exception", "unless", "probably", "I think") |
| Analogy / simile | `n_analogies`, `has_analogy` | "like a", "is like", "as if", "similar to", "analogy", "metaphor" |
| Moral words | `n_moral_good/_bad/_frame`, `moral_*_rate` (+ totals `n_moral`, `moral_rate`, `has_moral`) | three disjoint lists: good (righteous, noble, virtuous, "good person"), evil (evil, immoral, wicked, villain, corrupt, "bad guy") and neutral framing (moral, ethics, "right and wrong") |

`*_rate` is per 100 words. Quoted (`>`) lines and delta marks are removed first, as in the
fallacy pipeline. Hedge and analogy detection are regex lexicons (lists at the top of
`features.py`), so treat them as noisy proxies and tune the lists if you spot misses.

## Caveat

Length drives most of these: delta comments are about twice as long and therefore have
more of everything. Control for length, or compare comments within the same post, before
interpreting any other feature's effect.

## Model 1: logistic regression

```bash
.venv/bin/python project/notebooks/interpretable-features/train_logreg.py   # fit, CV, bootstrap, word-level attribution
.venv/bin/python project/notebooks/interpretable-features/build_report.py   # -> figures/logreg_report.html
```

L2 logistic regression (balanced class weights) on **20 separate features**, winsorized and standardized, using only
comments with more than 100 words (`--min-words`), 5-fold CV grouped by post, post-clustered bootstrap CIs:
length, time, source, word length, sentence length, hedges, analogies, other numbers, years, good / evil / framing moral
words, and one mean-window probability per fallacy type (8, from `fallacy-analysis/score_comments.py`).
`figures/logreg_report.html` is self-contained: (1) a coefficient chart with related features listed together, (2) a
word-as-pixel grid for 12 random examples (3 each of true/false positives and negatives). In the grid and tabs the features
are **grouped** (Fallacy = 8 types, Good / evil = 3 lists, Numbers = years + other numbers); a group's pixel is the sum of its
features' effects at that word, and tooltips show the per-feature breakdown. Results land in `results/`.

The report's second section has an **Overview** (12 random examples) and one tab per feature
(or click a column header): the 3 comments in each outcome (correct/wrong x delta/no delta)
where that group's net effect on the prediction was largest (|log-odds|, ties broken at random,
comments up to 300 words), drawn as a pixel grid plus in-text highlighting. A group view
rescales colour to that group's own range. Deep links: `logreg_report.html#feature=moral_rate`.

The **"Argument features only: hide length & time"** button hides those two features from the coefficient chart,
the grid and the tabs, and rescales axes and colours to the rest (also `#hide=lt` in the URL). The word-level grid
still comes from the full model. The coefficient chart switches to a **model refit without length and time**
(`refit_*` columns in `results/logreg_coefficients.csv`, same post-clustered bootstrap), with a second button to
flip back to the full model's coefficients (`#hide=lt&coef=full`).
