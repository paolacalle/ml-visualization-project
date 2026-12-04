"""Cheap lexical / structural features (step 1 of plan.md), complementing interpretable-features/features.py.

Pure functions, no model or data access. Same preprocessing as features.py: quoted ('>') lines and delta marks
are dropped (via clean_comment), and links are removed before counting words. Quote features are the exception:
they are computed on the raw body, since quoting is the thing they measure.

Rates are per 100 words (same word definition as features.py, so n_words agrees).
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interpretable-features"))
from features import MD_LINK_RE, SENT_SPLIT_RE, URL_RE, WORD_RE, clean_comment  # noqa: E402

YOU_RE = re.compile(r"\b(?:you|your|yours|yourself|yourselves|you['’](?:re|ve|d|ll)|ya|u|ur)\b", re.I)
I_RE = re.compile(r"\b(?:i|me|my|mine|myself|i['’](?:m|ve|d|ll))\b", re.I)
WE_RE = re.compile(r"\b(?:we|us|our|ours|ourselves|we['’](?:re|ve|d|ll))\b", re.I)
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|nothing|nobody|none|nowhere|neither|nor|cannot|without)\b|n['’]t\b", re.I)
INLINE_QUOTE_RE = re.compile(r"[\"“][^\"“”\n]{3,}?[\"”]")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+\S", re.M)
HEADER_RE = re.compile(r"^\s*#{1,6}\s+\S", re.M)
EMPHASIS_RE = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__|(?<![*\w])\*[^*\s][^*\n]*\*(?![*\w])")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")
CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
# Courtesy markers (cf. Danescu-Niculescu-Mizil et al. 2013 politeness strategies: gratitude, apology, please, deference).
COURTESY_RE = re.compile("|".join([
    r"\bthanks?\b", r"\bthank you\b", r"\bthx\b", r"\b(?:i )?appreciate\b", r"\bgrateful\b",
    r"\bsorry\b", r"\bapologi[sz]e\b", r"\bmy apologies\b", r"\bmy bad\b", r"\bplease\b", r"\bpls\b",
    r"\b(?:good|great|fair|valid|interesting|excellent) (?:point|question|argument)s?\b", r"\byou(?:['’]re| are) right\b",
    r"\bi (?:see|understand|get) (?:your|where you|what you)\b", r"\bi agree\b", r"\bwith (?:all due )?respect\b",
    r"\brespectfully\b",
]), re.I)

LEXICAL_FEATURES = [
    "question_rate", "has_question", "frac_question_sents", "exclaim_rate",
    "you_rate", "i_rate", "we_rate", "negation_rate",
    "has_quote", "n_quote_blocks", "quote_frac", "inline_quote_rate",
    "n_paragraphs", "words_per_paragraph", "has_list", "n_list_items", "has_header", "emphasis_rate", "caps_rate",
    "courtesy_rate", "has_courtesy",
]
VADER_FEATURES = ["vader_compound", "vader_sent_mean", "vader_sent_sd", "vader_frac_pos", "vader_frac_neg",
                  "vader_pos", "vader_neg", "vader_neu"]


def _prose(text: str) -> str:
    return URL_RE.sub(" ", MD_LINK_RE.sub(r"\1", text))


def quote_stats(body: str | None) -> dict[str, float]:
    """Quoted ('>') blocks in the raw body: count of contiguous blocks and share of characters."""
    text = html.unescape(html.unescape(body or ""))
    lines = text.splitlines()
    quoted = [ln.lstrip().startswith(">") for ln in lines]
    blocks = sum(1 for i, q in enumerate(quoted) if q and (i == 0 or not quoted[i - 1]))
    total = sum(len(ln.strip()) for ln in lines)
    q_chars = sum(len(ln.strip()) for ln, q in zip(lines, quoted) if q)
    return {"n_quote_blocks": blocks, "has_quote": int(blocks > 0), "quote_frac": q_chars / total if total else 0.0}


def sentences(prose: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(prose) if WORD_RE.search(s)]


def extract_lexical(body: str | None) -> dict[str, float]:
    text = clean_comment(body)
    prose = _prose(text)
    n_words = len(WORD_RE.findall(prose))
    per100 = 100.0 / max(n_words, 1)
    sents = sentences(prose)
    paras = [p for p in PARA_SPLIT_RE.split(text) if WORD_RE.search(p)]
    n_q = prose.count("?")
    n_list = len(LIST_ITEM_RE.findall(text))
    out = {
        "question_rate": n_q * per100,
        "has_question": int(n_q > 0),
        "frac_question_sents": sum(s.endswith("?") for s in sents) / len(sents) if sents else 0.0,
        "exclaim_rate": prose.count("!") * per100,
        "you_rate": len(YOU_RE.findall(prose)) * per100,
        "i_rate": len(I_RE.findall(prose)) * per100,
        "we_rate": len(WE_RE.findall(prose)) * per100,
        "negation_rate": len(NEGATION_RE.findall(prose)) * per100,
        "inline_quote_rate": len(INLINE_QUOTE_RE.findall(prose)) * per100,
        "n_paragraphs": len(paras),
        "words_per_paragraph": n_words / len(paras) if paras else 0.0,
        "has_list": int(n_list >= 2),
        "n_list_items": n_list,
        "has_header": int(bool(HEADER_RE.search(text))),
        "emphasis_rate": len(EMPHASIS_RE.findall(text)) * per100,
        "caps_rate": len(CAPS_WORD_RE.findall(prose)) * per100,
        "courtesy_rate": len(COURTESY_RE.findall(prose)) * per100,
        "has_courtesy": int(bool(COURTESY_RE.search(prose))),
    }
    out.update(quote_stats(body))
    return out


_VADER = None


def extract_vader(body: str | None) -> dict[str, float]:
    """VADER on the whole comment (saturates for long text) plus per-sentence summaries (length-robust)."""
    global _VADER
    if _VADER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _VADER = SentimentIntensityAnalyzer()
    prose = _prose(clean_comment(body))
    doc = _VADER.polarity_scores(prose)
    comp = [_VADER.polarity_scores(s)["compound"] for s in sentences(prose)] or [0.0]
    n = len(comp)
    mean = sum(comp) / n
    return {
        "vader_compound": doc["compound"], "vader_pos": doc["pos"], "vader_neg": doc["neg"], "vader_neu": doc["neu"],
        "vader_sent_mean": mean,
        "vader_sent_sd": (sum((c - mean) ** 2 for c in comp) / n) ** 0.5,
        "vader_frac_pos": sum(c >= 0.05 for c in comp) / n,
        "vader_frac_neg": sum(c <= -0.05 for c in comp) / n,
    }
