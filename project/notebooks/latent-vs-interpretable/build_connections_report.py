"""Build figures/connections_report.html: how the LLM's hidden (latent) features connect to features we can name.

Written for readers new to the project. Reads results/probe_matrix.csv (step 4a), results/ft_fold0_probes.csv (step 5)
and results/connections.json (connect_features.py). Self-contained; open in a browser.

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/build_connections_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_features import OUT_DIR  # noqa: E402
from connect_features import FAMILY  # noqa: E402

RESULTS, FIGS = HERE / "results", HERE / "figures"

FAMILY_ORDER = ["Length & timing", "Layout & style", "Questions & addressing the reader", "Stance & hedging",
                "Evidence & quoting", "Argument & rhetoric", "Moral language", "Sentiment", "Politeness", "Tone & toxicity"]
FAMILY_BLURB = {
    "Length & timing": "how long the comment is, how soon after the post it came",
    "Layout & style": "paragraphs, lists, bold text, word and sentence length",
    "Questions & addressing the reader": "asking questions, saying “you”",
    "Stance & hedging": "“I” / “we”, negations, hedges like “maybe” or “I think”",
    "Evidence & quoting": "numbers, years, sources, quoting the post, analogies",
    "Argument & rhetoric": "appeals to logic, emotion or credibility; 8 kinds of fallacy (scored by models)",
    "Moral language": "words like “evil”, “noble”, “ethics”",
    "Sentiment": "positive / negative word use (VADER lexicon)",
    "Politeness": "courtesy phrases, a politeness classifier",
    "Tone & toxicity": "exclamation marks, ALL CAPS, toxicity and insult scores (models)",
}
LABELS = {
    "log_n_words": "Length (words)", "log_hours_since_post": "Time since post",
    "has_source": "Cites a source", "avg_word_len": "Word length", "avg_sent_len": "Sentence length",
    "number_rate": "Numbers", "year_rate": "Years", "hedge_rate": "Hedges", "analogy_rate": "Analogies",
    "moral_good_rate": "“Good” moral words", "moral_bad_rate": "“Evil” moral words", "moral_frame_rate": "Ethics vocabulary",
    "fallacy_appeal_to_authority": "Fallacy: authority", "fallacy_appeal_to_majority": "Fallacy: majority",
    "fallacy_appeal_to_nature": "Fallacy: nature", "fallacy_appeal_to_tradition": "Fallacy: tradition",
    "fallacy_appeal_to_worse_problems": "Fallacy: worse problems", "fallacy_false_dilemma": "Fallacy: false dilemma",
    "fallacy_hasty_generalization": "Fallacy: hasty generalization", "fallacy_slippery_slope": "Fallacy: slippery slope",
    "question_rate": "Question marks", "has_question": "Asks any question", "frac_question_sents": "Share of questions",
    "exclaim_rate": "Exclamation marks", "you_rate": "“You”", "i_rate": "“I”", "we_rate": "“We”",
    "negation_rate": "Negations", "has_quote": "Quotes the post", "n_quote_blocks": "Quote blocks",
    "quote_frac": "Share quoted", "inline_quote_rate": "Inline “quotes”", "n_paragraphs": "Paragraphs",
    "words_per_paragraph": "Paragraph length", "has_list": "Has a list", "n_list_items": "List items",
    "emphasis_rate": "Bold / italics", "caps_rate": "ALL CAPS", "courtesy_rate": "Courtesy phrases",
    "has_courtesy": "Any courtesy phrase", "vader_compound": "Overall sentiment", "vader_sent_mean": "Avg sentence sentiment",
    "vader_sent_sd": "Sentiment swings", "vader_frac_pos": "Share positive sentences", "vader_frac_neg": "Share negative sentences",
    "vader_pos": "Positive words", "vader_neg": "Negative words", "vader_neu": "Neutral words",
    "polite_score": "Politeness score", "p_impolite": "Impoliteness (model)", "tox_toxic": "Toxicity", "tox_insult": "Insult",
    "tox_obscene": "Obscenity", "tox_identity_attack": "Identity attack", "rhet_ethos": "Appeal to credibility",
    "rhet_pathos": "Appeal to emotion", "rhet_logos": "Appeal to logic",
}


def records(path: Path) -> list[dict]:
    return json.loads(pd.read_csv(path).to_json(orient="records", double_precision=4))


def main() -> None:
    reg = pd.read_csv(OUT_DIR / "library_registry.csv").set_index("name")
    conn = json.loads((RESULTS / "connections.json").read_text())
    feats = sorted({f for c in conn["configs"].values() for f in c["features"]})
    missing = [f for f in feats if f not in LABELS]
    assert not missing, missing
    data = {
        "labels": LABELS, "desc": reg["description"].to_dict(),
        "family": {f: FAMILY[reg.loc[f, "group"]] for f in reg.index},
        "families": [{"name": f, "blurb": FAMILY_BLURB[f]} for f in FAMILY_ORDER],
        "probe": records(RESULTS / "probe_matrix.csv"),
        "ftprobe": records(RESULTS / "ft_fold0_probes.csv"),
        "coverage": records(RESULTS / "embedding_coverage.csv"),
        "conn": conn,
    }
    html = (HERE / "connections_template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "connections_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
