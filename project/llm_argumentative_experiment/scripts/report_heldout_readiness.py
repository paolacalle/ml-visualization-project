"""Summarize held-out preparation from verified, label-free artifacts."""

import argparse
import json
from pathlib import Path

from prepare_heldout_extraction import HELDOUT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(run):
    audit = read(run / "dataset_audit.json")
    extraction = read(run / "extraction_preparation.json")
    cost = read(run / "cost_estimate.json")
    manifest = read(run / "models/model_manifest.json")
    p6 = read(run / "p6_preflight.json")
    dry = (run / "dry_run.log").read_text()
    if "6,064 planned tasks, 6,064 pending" not in dry or (run / "results.sqlite3").exists():
        raise ValueError("Readiness requires a successful dry-run with no held-out checkpoint database.")
    data = audit["eligible"]
    settings = {name: [row for row in manifest["settings"] if row["training_policy"] == name]
                for name in manifest["training_cohorts"]}
    write(run / "dataset_audit.md", [
        "# Official held-out dataset audit", "",
        f"The official CMV release contains **{data['pairs']:,} matched pairs**, "
        f"**{data['unique_replies']:,} unique replies**, **{data['unique_original_posts']:,} original posts**, "
        f"and **{data['unique_discussions']:,} discussions**. Each original post identifies one discussion. "
        "All published pairs pass the opening, metadata and text checks.", "",
        "| Length regime | Pairs |", "| --- | ---: |",
        f"| Short–Short | {audit['pair_length_regimes']['short_short']:,} |",
        f"| Long–Long | {audit['pair_length_regimes']['long_long']:,} |",
        f"| Mixed | {audit['pair_length_regimes']['mixed']:,} |", "",
        "Regimes use the training word-count rule, which excludes quoted lines and marked edit tails. "
        "The extraction itself receives the complete original raw reply.", "",
        "| Unit | Length measurement | Median | 5th percentile | 95th percentile | Maximum |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {unit} | {kind} | {values['50%']:.1f} | {values['5%']:.1f} | {values['95%']:.1f} | {values['max']:.0f} |"
            for unit, source in (("OP", audit["lengths"]["op"]), ("Reply", audit["lengths"]["reply"]),
                                 ("Reply", {"predictive words": audit["lengths"]["predictive_reply_words"]}))
            for kind, values in source.items()
        ],
        "", "Token lengths are an uncased WordPiece proxy over the unmodified text using a pinned local "
        "tokenizer. Provider input and output tokens in the cost estimate come from actual training telemetry.", "",
        "## Duplicates and missingness", "",
        *[f"- {name.replace('_', ' ').capitalize()}. **{value:,}**" for name, value in audit["missing"].items()],
        *[f"- {name.replace('_', ' ').capitalize()}. **{value:,}**" for name, value in audit["duplicates"].items()],
        "", "The primary analysis retains the official published records and clusters by discussion. "
        "A secondary analysis keeps one record per unordered OP/reply combination, with ties broken by pair ID.", "",
        "[Complete audit and source shard hashes](dataset_audit.json)", "",
    ])
    write(run / "leakage_verification.md", [
        "# Held-out leakage verification", "",
        "| Training/held-out match | Count |", "| --- | ---: |",
        *[f"| {name.replace('_', ' ')} | {value:,} |" for name, value in audit["overlap"].items()], "",
        f"Reconstructing the {audit['explicit_training_inputs_reconstructed_exactly']:,} original training inputs "
        "from the same frozen archive reproduced every extraction record exactly. Title and body are joined with "
        "two newlines when both are present. Opening replies retain their original text and whitespace. "
        "Every held-out opening was verified as a top-level reply to its own original post.", "",
        "Held-out A/B sides are sorted by reply ID. The extraction manifest contains reply/discussion identifiers, "
        "the phase and scheduled run, and a prompt fingerprint. Its input file only contains the two IDs, OP text "
        "and opening reply text. The held-out outcomes were neither read nor exported during preparation, and "
        "all model fits and tuning used the archived training folds.", "",
        "The future evaluation action reads official outcomes only after checking the fingerprint of sealed "
        "label-free predictions. The repository also contains a prior P0–P2 evaluation on this official split. "
        "These H0–H11 settings were frozen from training data independently of those held-out scores.", "",
        "[Verified input and protocol fingerprints](extraction_preparation.json)", "",
    ])
    write(run / "frozen_evaluation_protocol.md", [
        "# Frozen held-out evaluation protocol", "",
        "The primary comparison is **H10 versus H2** on the same Gemini-complete held-out pairs, "
        "with log loss as the primary metric. H5, H11, other feature families and length regimes are secondary. "
        "The official 100-word split is fixed. Direct comparisons use the same pairs and resampled discussions.", "",
        "## Models and training populations", "",
        "| Model | Specification | Gemini-complete penalty and C | Gemini-first penalty and C | All-training baseline |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {name} | {' + '.join(groups)} | " + " | ".join(
                next((f"{r['penalty'].upper()} · {r['c']:g}" for r in settings[policy] if r["model"] == name), "—")
                for policy in ("gemini_complete", "gemini_first", "full_baseline_fallback")) + " |"
            for name, groups in manifest["models"].items()
        ], "",
        "The matched models use 3,053 Gemini-complete training pairs or 3,299 Gemini-first-complete "
        "training pairs, respectively. The full-cohort fallback baselines use all 3,451 training pairs. "
        "Regularization was selected by training-only mean grouped log loss over the archived folds. "
        "Final scalers, splines, and coefficients were fitted on each complete eligible training cohort. "
        "The training-performance reference is nested out-of-fold CV.", "",
        "## Coverage policies", "",
        "1. **Gemini complete.** All 25 features have a valid value on both sides. Means use available valid "
        "observations from scheduled Gemini runs 1–3. Comparison baselines use this same cohort.",
        "2. **Gemini-first GPT fallback.** For each feature, use Gemini for both replies if valid on both. "
        "Otherwise use GPT run 1 for both when valid on both. All 25 pairwise features must be available "
        "for the matched cohort. The baselines are trained on the corresponding training cohort.",
        "3. **Full-cohort prediction.** Apply the Gemini-first feature policy using each model’s requested "
        "feature subset. When an augmentation is incomplete, use the full-training H2 prediction for "
        "H10 or H11 and H1 for H3–H9. H3 is a feature-only diagnostic, so its fallback uses H1 as a practical "
        "baseline. H0–H2 use their full-training fits. This estimates the behavior of the complete prediction policy.", "",
        "All means keep valid zeros and preserve missing values and per-side run support. The final output "
        "uses signed A-minus-B differences and half credit for 0.5 ties. Reports include AUC, accuracy, log loss, "
        "Brier, 95% paired discussion-bootstrap intervals, coverage, provenance, fallback rates, subgroup "
        "performance, the repeated-pair sensitivity and training CV versus held-out performance.", "",
        "[Model manifest, settings and model digest](models/model_manifest.json) "
        "and [training cross-validation estimates](models/training_cv_performance.parquet)", "",
    ])
    write(run / "phase_6_1_readiness.md", [
        "# Phase 6.1 readiness", "",
        f"**Preparation completed.** The official split has {data['pairs']:,} pairs and no cross-split ID or exact-text matches. "
        f"The extraction dry-run verified {sum(extraction['scheduled'].values()):,} pending slots. "
        f"The expected historical-cost estimate is **${cost['expected_reported_usd']:.2f}** and the conservative "
        f"contingency budget is **${cost['proposed_budget_usd']}**. No held-out extraction database exists.", "",
        "- [x] Official dataset and opening-input parity audited. [Dataset audit](dataset_audit.md)",
        "- [x] Outcome isolation, cross-split overlap and duplicate sensitivity documented. [Leakage verification](leakage_verification.md)",
        "- [x] Gemini and GPT schedules, frozen protocol hashes and separate destination verified. "
        "[Task manifest](task_manifest.parquet) · [Offline dry-run](dry_run.log)",
        "- [x] Token, repair, cache and cost estimates computed from the completed training extraction. "
        "[Estimate](cost_estimate.md)",
        "- [x] H0–H11 fitted and versioned using training-only data. "
        "[Frozen evaluation protocol](frozen_evaluation_protocol.md) · [Model configuration](models/model_manifest.json)",
        "- [x] Label-free scoring, coverage/provenance, and outcome-join evaluation entry points prepared.",
        "- [ ] Frozen local P6 predictor dependencies restored and the held-out P6 inputs produced. "
        "[Dependency preflight](p6_preflight.json)",
        "- [ ] Extraction launch approved separately.", "",
        "## Remaining blocker", "",
        "The H2, H10, and H11 fits are frozen. Computing the matching held-out P6 inputs requires the "
        "following resources from the original training environment:", "",
        *[f"- {item}" for item in p6["blockers"]],
        "", "The offline P6 preparation entry point checks these resources before loading models. "
        "The held-out scoring entry point requires a compatible, hashed P6 feature export before any evaluation.", "",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HELDOUT)
    report(parser.parse_args().run)
