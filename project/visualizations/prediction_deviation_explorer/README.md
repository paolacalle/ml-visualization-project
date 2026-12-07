# Prediction Disagreement Explorer

Open the generated `index.html` in a modern browser. The slide opens directly from disk and embeds D3, the frozen data, and all the application code.

From the repository root, regenerate it with the project Python environment and PyArrow installed.

```sh
.venv/bin/python project/visualizations/prediction_deviation_explorer/build.py
```

The builder reads the existing exports under `project/llm_argumentative_experiment/data/results/heldout`. It uses the prepared extraction inputs for the original text, the visualization Parquet files for the predictions and annotations, and the read-only `results.sqlite3` archive for validated source offsets. Pass `--heldout` to point to the same export layout elsewhere. The generated slide is ignored by Git because it embeds the held-out text and annotation data.

The slide opens on **Corrected predictions**, with an example pair and a positive argumentative contribution already selected. Choose a point or use the pair menu to inspect another case. Click an argumentative contribution to locate its evidence, then click the highlighted text to see its associations. The graph and extraction-run controls let you inspect the individual annotations. Feature scores show the selected run values alongside the Gemini run means used by H10.

The four transition counts come from the 705-pair Gemini-complete primary cohort. Probabilities and log-odds are oriented toward the actual winner. Each shared term contributes its H10 term minus its H2 term, and each new term contributes its full H10 term. The builder checks both fitted model totals and the total difference against the frozen probabilities for every pair, with an absolute tolerance of `1e-10` log-odds. The slide repeats the difference check for the selected pair.

Text highlighting uses validated offsets from the archived reports. Excerpts with ambiguous offsets remain unplaced. Each graph retains its own reply, annotator, and extraction run.
