# Multi-Model Comparison Explorer

## Share the three-model explorer with the team

Share `dist/team-model-comparison-bundle.zip` from this directory in your team's
private folder or channel. Teammates can extract the ZIP and open the HTML in a
browser offline. The **Dataset** menu switches between 705 frozen held-out pairs
and 3,053 training pairs with archived outer-fold predictions. Both views compare
the same three models on their respective Gemini-complete cohorts.

| Bundle file | What to use it for |
| --- | --- |
| `team-model-comparison.html` | Run the explorer offline, including the case inspector |
| `predictions.csv` | Analyze 2,115 held-out model-by-pair predictions |
| `training-predictions.csv` | Analyze 9,159 out-of-fold model-by-pair predictions with outer fold IDs |
| `explorer-data.json` | Read the held-out data the HTML uses, including feature contributions and annotation evidence |
| `results.db` | Query predictions, texts, and archived annotations for the training and held-out cohorts in SQLite |
| `README.md` | Identify the models, data files, and database tables |

For browser-only use, share `dist/team-model-comparison.html` directly.

| Team label | Frozen model |
| --- | --- |
| Text measures | H2 · Linguistic P6 |
| Argument structure | H3 · Argumentative only |
| Combined | H10 · Linguistic and argumentative features |

The team build reads these display names, its default comparison, and the controls it hides from the `explorer-config` block in `team_intro.html`.

To regenerate the standalone HTML and ZIP from the repository root with PyArrow installed, run

```sh
.venv/bin/python project/visualizations/prediction_deviation_explorer/build.py --team
```

The build writes both files to `dist/`. The bundle contains original posts and
replies for both cohorts. To build it, keep the frozen held-out exports and the
sibling `full_training` export directory available locally.

The database includes the structured extraction and validated spans for
successful annotation runs, plus status records for failed runs. The training
case inspector shows the archived run scores. Training graph evidence is
available in the database. To compare the prediction counts and accuracy by split
in a SQLite client, run

```sql
SELECT split, model, COUNT(*) AS pairs, AVG(correctness_credit) AS accuracy
FROM predictions
GROUP BY split, model
ORDER BY split, model;
```

## Full explorer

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

## Training ensemble exploration

Select **Training · nested outer predictions** in the **Dataset** menu to compare the archived-training H2, H3, and H10 predictions with E0–E8. The training comparison has its own 3,053-pair cohort and registry. The ensemble panel shows H2/H3 mixture weights, E2 stacking coefficients, or the base selected by E6–E8. The confidence scatter opens on decisive H2/H3 disagreements. The diagonal marks equal raw confidence, and selecting a point opens its argument inspector. The manual slider previews a blend for the selected training pair. Frozen held-out is the default dataset and keeps its published model registry and exact feature decomposition.

E6 uses archived raw margins. E7 ranks margins after training-only, positive zero-intercept logit scaling. E8 chooses relative margin multipliers using the archived grouped inner validation folds. Each selector returns the chosen base model’s original probability and gives H2 priority for equal confidence. The report includes raw and calibrated confidence curves, model selection rates, and accuracy among decisive disagreements.

Regenerate the training-only report and exports before rebuilding the slide.

```sh
.venv/bin/python project/llm_argumentative_experiment/scripts/evaluate_ensembles.py
.venv/bin/python project/visualizations/prediction_deviation_explorer/build.py
```

The training run writes `ensemble_report.md`, Parquet and CSV tables, and `visualization.json.gz` under `project/llm_argumentative_experiment/data/results/full_training/predictive/ensembles`. Use `--audit-only` to check candidate availability or `--core-only` to run E0–E3. The slide builder picks up the training visualization export when it exists, and also accepts it through `--ensemble-visual`. The training view includes original replies and archived run scores. Its graph excerpts and exact feature decomposition are available in the frozen held-out view.
