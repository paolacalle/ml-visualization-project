# Phase 1 · Argumentative annotations in Change My View

On replies annotated by both models, Gemini and GPT found **opposite premise-prevalence gaps** between delta and comparison branches. Both models found fewer reply-to-OP links per 100 words in delta-branch openings. Counts of reply components and relationships were sensitive to reply length, especially for Gemini.

## Figures

1. [Annotation coverage and class balance](figures/01_annotation_coverage.png)
2. [Reply component prevalence by outcome](figures/02_component_prevalence.png)
3. [Reply relationship prevalence by outcome](figures/03_relationship_prevalence.png)
4. [Directional differences in raw counts](figures/04_diverging_effect_sizes.png)
5. [Cross-annotator prevalence gaps on shared replies](figures/05_cross_annotator_effects.png)
6. [Raw counts versus counts per 100 reply words](figures/06_raw_vs_normalized.png)

## Findings and features to investigate

- **Reply-to-OP links per 100 words** were lower in delta-branch openings for both models in training and held-out. On the shared training replies, the first-run gaps were −0.43 for Gemini (95% CI −0.55 to −0.31) and −0.31 for GPT (−0.40 to −0.22). Held-out gaps were smaller, at −0.16 and −0.18, with wider intervals. Questions per 100 words also pointed downward in both cohorts and models, with less precise held-out estimates.
- **Evidence** appeared more often in delta-branch openings on the shared sample, with a larger gap in Gemini. First-run training gaps were +8.8 percentage points for Gemini and +2.7 for GPT. Held-out gaps were +3.8 and +1.0. The evidence count per 100 words stayed higher across all Gemini runs in both cohorts. GPT's held-out rate difference was approximately zero. Review examples from both models before interpreting this as a shared signal.
- **Premise labels** are a priority for investigating annotator differences. On first-run shared replies, the prevalence gap was +2.6 points in Gemini and −2.1 in GPT for training, and +2.6 and −6.4 for held-out. The paired gap between models was +4.7 points in training (95% CI +2.2 to +7.2) and +9.0 in held-out (+3.3 to +14.7). The paired difference passed a 5% false discovery rate threshold across all three Gemini comparisons in each cohort. Reply links marked explicit also merit inspection. On shared first-run replies, Gemini marked at least one explicit reply link in about 93% of both cohorts, compared with 16% and 14% for GPT.
- **Raw graph volume** is sensitive to length. In Gemini training run 1, the standardized gap for total reply components moved from +0.25 for raw counts to −0.12 per 100 words. For reply-origin edges it moved from +0.22 to −0.14. Across usable first-run annotations, delta-branch openings had longer median replies in each model and cohort.
- **Qualifies links** were rare on first-run shared replies, appearing in about 5% of Gemini graphs and under 1% of GPT graphs. The outcome gaps were under one percentage point for both models in both cohorts. The sparse counts limit interpretation, even though qualification is an interpretable relationship.

## Annotation audit

An annotation task contains one original post and one opening reply. Each task has a discussion ID, reply ID, model, run number, and archived prompt hash. Other replies and the outcome are absent from the annotation prompt. An OP can be annotated independently in several graphs. Component IDs are local to a graph. The feature table has one row per scheduled reply and run, and each outcome comparison uses each reply once within that run.

The labels are the published matched-pair outcomes. A positive opening belongs to a branch that eventually received an OP-awarded delta. An award may occur later in the branch. The comparison class is the published matched comparison, so its size reflects the pair selection and reply deduplication.

| Cohort | Scheduled unique replies (delta / comparison) | Discussions | Runs (Gemini / GPT) | Usable in run 1 (Gemini / GPT) | Shared in run 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 6,581 (3,433 / 3,148) | 2,507 | 3 / 1 | 5,621 / 5,545 | 4,766 |
| Held-out | 1,516 (802 / 714) | 542 | 3 / 1 | 1,272 / 1,252 | 1,061 |
| Repeatability pilot | 200 (100 / 100) | 98 | 7 / 7 | 173 / 173 | 150 |

The main charts show run 1 from `google/gemini-2.5-flash-lite` and `openai/gpt-5-nano`. Training and held-out remain separate. The repeatability pilot is reported independently because the training archive reuses 800 completed pilot results, including failures. Smoke, optimization, and diagnostic runs for Gemini, GPT, and Qwen are inventoried separately from the outcome comparisons. The repository also contains standalone development JSONs under `experiments/` and the Qwen raw smoke directory.

Across the three analytical cohorts, 29,870 of 35,188 scheduled annotations were usable. The remainder consisted of 4,412 validation failures and 906 API failures. No scheduled rows were missing in these cohorts. Failed rows retain their status with null feature values. Accepted annotations can contain zero occurrences, including zero reply nodes or zero edges. Validation warnings are retained as an audit count. Run and outcome coverage, successful reply overlap, and stage-specific issues are in the audit tables. Across any usable run, both models covered 5,186 training replies and 1,164 held-out replies.

## Features and statistics

- The archived taxonomy defines five component roles (`claim`, `premise`, `evidence`, `conclusion`, `question`) and five edge types (`supports`, `attacks`, `concedes`, `qualifies`, `references`). A reply component can have multiple roles. Role shares use the number of reply components as the denominator and may sum above 100%.
- The tables include graph-wide and reply-origin edge types and explicit/inferred counts. Source and target node ownership identify reply-to-OP, reply-to-reply, and OP-to-OP edges. Type and direction shares use the relevant edge total. Reply-origin counts use the archived word count for rates per 100 words. Graph-wide and OP-only rates use the eligible directed node pairs, omitting self-loops. Multiple edge types can occupy one directed node pair. A zero denominator produces an undefined rate or share.
- Each within-run estimate uses all usable replies for that feature, with sample sizes shown by outcome. The tables report outcome means and medians, signed delta-minus-comparison differences, absolute prevalence gaps, and 95% confidence intervals. The `delta_mean` and `comparison_mean` fields for presence and composition are fractions, and their differences and intervals use percentage points. Standardized count and rate differences divide the mean gap by the square root of the equally weighted within-outcome variances.
- Two-sided tests use a discussion-clustered sandwich standard error and a t reference with the number of contributing discussions minus one degree of freedom. Standardized intervals use the delta method for the pooled scale. Benjamini–Hochberg adjustment covers the estimable tests within each cohort and annotation run, and separately within each cross-model run pairing. A blank estimate or test indicates insufficient variation or data for that statistic.
- Cross-annotator comparisons use the same eligible replies for both models within each feature. They report prevalence by model, both models' outcome gaps, and the paired difference between those gaps. Presence rows give both-present, neither-present, model-only counts, and positive Jaccard agreement. The direction label uses a descriptive 2-point threshold for prevalence and 1 point for composition. The intervals provide a separate measure of uncertainty.

The estimates describe the archived matched samples. Discussion clustering accounts for correlated observations when estimating uncertainty. Other reply or discussion characteristics may explain outcome differences. Coverage varies by model and outcome, and some accepted GPT graphs contain no reply nodes. These patterns can affect comparisons even on shared replies. Word normalization uses the project's word-count rule, which excludes quoted lines and marked edit tails, while the annotators saw the full text. Model agreement measures convergence between annotations. Establishing annotation accuracy would require a reference review.

## Deliverables and reproduction

Run the analysis from the repository root with Python and the project data available.

```bash
.venv/bin/python -B project/visualizations/argumentative_phase1/analyze.py
```

The script uses pandas, NumPy, SciPy, PyArrow, PyYAML, and Matplotlib. It reads the existing local archives and checks analytic extraction IDs and statuses against the saved run exports. For SQLite files with a nonempty write-ahead log, it opens a temporary copy of the database and log to read committed records. The archive inputs stay read-only. Use `--figures-only` to redraw from the CSVs or `--output PATH` to write to a separate directory.

| Artifact | Contents |
| --- | --- |
| [Feature dataset](tables/features.parquet) and [feature catalog](tables/feature_catalog.json) | Reply/run metadata, completeness, counts, booleans, rates, and shares for 25 graph features |
| [Feature comparisons](tables/feature_comparisons.csv) | Within-model outcome comparisons by cohort and run |
| [Cross-annotator comparisons](tables/cross_annotator_comparisons.csv) | Paired comparisons on shared replies with outcome-specific sample sizes |
| [Run coverage](tables/run_coverage.csv), [model coverage](tables/model_coverage.csv), and [overlap](tables/model_overlap.csv) | Counts by outcome and status, including valid reply overlap across runs |
| [Validation issues](tables/validation_issues.csv), [diagnostic inventory](tables/diagnostic_inventory.csv), and [diagnostic overlap](tables/diagnostic_overlap.csv) | Saved errors, warnings, and development-run coverage |
| [Example feature index](tables/example_feature_index.parquet) and [example pair links](tables/example_pair_links.parquet) | Present and absent examples, outcome, matched pair IDs, side, and archived prediction source |

To retrieve an example, filter the feature index by feature, presence, cohort, model, and run. Join to the feature dataset on those run and reply IDs for the `text_source` and `annotation_database` paths. The text export links by `discussion_id` and `reply_id` and contains the OP and opening reply. The SQLite result links by `extraction_id`. Join the pair links on cohort, discussion, and reply for the published pair ID, side, and prediction source. Training predictions are archived out-of-fold estimates. Held-out predictions are archived frozen estimates. Both files express the probability that side A wins, so the other side uses the complement.
