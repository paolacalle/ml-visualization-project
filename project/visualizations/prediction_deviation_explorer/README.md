# Multi-Model Comparison Explorer

Open the generated `index.html` in a modern browser. The slide opens directly from disk and embeds D3, the frozen data, and the application code.

From the repository root, regenerate it with the project Python environment and PyArrow installed.

```sh
.venv/bin/python project/visualizations/prediction_deviation_explorer/build.py
```

The builder reads the existing exports under `project/llm_argumentative_experiment/data/results/heldout`. It uses prepared extraction inputs for the original text, visualization Parquet files for predictions and annotations, and the read-only `results.sqlite3` archive for validated source offsets. Pass `--heldout` to point to the same export layout elsewhere. Git ignores the generated slide because it embeds held-out text and annotation data.

## Models and cohorts

The registry includes H0 (word count and its spline terms), H1 (length and timing), H2 (Linguistic P6), H3 (argumentative only), H9 (controls and argumentative features), H10 (linguistic and argumentative features), and H11 (linguistic and selected argumentative quality features). The latent registry slot stays disabled until matching predictions exist in the held-out visualization export. Training predictions stay outside the explorer.

The slide opens on **H2 versus H10** and a case only H10 predicts correctly. Use **Comparison preset** for H2 versus H3, H2 versus H10, or H3 versus H10. **Swap models** reverses the sign of the probability and log-odds changes. Model changes keep the selected pair when it remains comparable. If the current transition or minimum-error filter would hide that pair after the switch, the explorer clears that filter.

The eligible population is the published 705-pair Gemini-complete policy. **Selected models’ overlap** uses rows with valid predictions from both selected models. **Fixed common cohort** intersects coverage across all available registered models, yielding the same 705 pairs in the current export. The summary and histogram describe the selected evaluation cohort. The transition, discussion, length, annotation, and error filters narrow the two scatter plots.

An exact 50% prediction is a tie and earns half credit in accuracy. Tie-involved pairs have their own category and are excluded from the agreement and disagreement denominator. Prediction correlation is Pearson correlation of the two models’ actual-winner pairwise win probabilities.

## Linked views

**Reply Scatter** uses each frozen model’s probability that Reply A wins its pair and its complement for Reply B. Every point represents a pair-specific reply occurrence, identified by pair ID and side. The unique-reply count uses discussion and reply ID. The actual delta outcomes occupy two columns with stable horizontal jitter. Signed error is the pairwise win probability minus actual delta. The error filter applies to both scatters and keeps whole pairs because both replies have the same absolute error for each model.

The prediction decomposition groups the signed difference into shared features, comparison-only terms, and removed reference-only terms. Expand **Length and timing** and then **Word Count** or **Reply Timing** to inspect their spline bases. **Hide near-zero details** rolls rows below `0.0010` absolute log-odds into signed subtotals. The builder verifies every available additive model score against the exported probability, and the slide verifies the selected pair’s difference.

**Annotation availability** uses each annotator’s archived extraction status. Fully successful means all scheduled slots succeeded for both replies. Shared means both replies succeeded in at least one matching run. Partial means some slots succeeded and some did not. The inspector prefers a shared successful run when opening a new pair or switching annotators.

Click an argumentative feature to see its Gemini means, valid observation counts, run scores, and linked excerpts. A run button opens that exact run and keeps each reply’s graph distinct. Valid zeros count as observations. Excerpts with ambiguous offsets stay unplaced.

Choose a relationship in the legend to isolate that type across visible graphs. Solid arrows are explicit and dashed arrows are inferred. Hover or focus an arrow to preview both endpoint nodes and their archived source spans.
