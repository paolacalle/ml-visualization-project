# Three-model comparison explorer

Open `team-model-comparison.html` in a browser to use the explorer offline.
Use **Dataset** to switch between the frozen held-out results and training
out-of-fold predictions. Each training prediction was scored in its outer
validation fold.

The page calls the held-out pairs **Test pairs**. The data files and the database
call them held-out (`heldout`).

- `predictions.csv` and `training-predictions.csv` contain the predictions for
  the held-out and training cohorts, respectively. A blank predicted winner
  indicates a tie and earns 0.5 correctness credit. The training CSV includes
  the outer fold.
- `explorer-data.json` is the exact held-out dataset embedded in the HTML.
- `results.db` opens in any SQLite client. Query `predictions` for model scores,
  `pairs` for outcomes and outer folds, `annotation_runs` for scores, status,
  and archived structured extractions and validated spans, and `discussions`
  and `replies` for the original text. Join predictions to pairs on `split`
  and `pair_id`. In this database, the split values are `train` and `heldout`.

The data files identify the models by ID: H2 is Text measures (linguistic P6
features, length, and timing), H3 is Argument structure (argumentative features
only), and H10 is Combined (both sets). The data covers 705
held-out pairs and 3,053 training pairs under the Gemini-complete
policy. The bundle includes original post and reply text for both cohorts. Use
your team's private sharing channel.
