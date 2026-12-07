"""Simple, transparent text features for the interpretable delta classifier.

Pure functions, no model or data access, so every feature can be unit-checked by eye.
Quoted ('>') lines are dropped first (a quote is someone else's writing), matching the
fallacy-scoring pipeline.

Features (all numeric, one row per comment):
    n_words, n_chars           length of the comment (outside quotes)
    n_numbers, number_rate     numeric tokens other than years (incl. %, $, decimals, 1,000, "million") and per 100 words
    n_years, year_rate         standalone years 1500-2099
    has_number                 any numeric token
    n_urls, has_url            links (bare URLs and markdown [text](url))
    n_source_phrases           citation-style phrases ("according to", "a study", "source:" ...)
    has_source                 link OR citation phrase
    hours_since_post           comment time minus original post time (filled in by the caller)
    avg_word_len               mean characters per word
    avg_sent_len               mean words per sentence
    n_hedges, hedge_rate       hedges / concessions / exceptions, and per 100 words
    n_analogies, has_analogy   analogy / simile cues ("like a", "as if", "similar to" ...)
    n_moral(+_good/_bad/_frame), moral_*_rate   explicit moral vocabulary: good (righteous, noble), bad (evil, wicked,
                               immoral) and neutral framing (moral, ethics)
"""

from __future__ import annotations

import html
import re

DELTA_MARK_RE = re.compile(r"∆|Δ|!delta", re.I)
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.)[^)\s]*\)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# 12, 3.5, 1,000, 45%, $20 — but not digits glued to letters (e.g. "b2b", "3rd" is kept via suffix rule).
NUMBER_RE = re.compile(r"(?<![\w.])[$£€]?\d+(?:,\d{3})*(?:\.\d+)?%?(?:st|nd|rd|th)?(?![\w])", re.I)
# Number words are only counted when they are clearly quantities, not "one" as a pronoun.
NUMBER_WORD_RE = re.compile(
    r"\b(?:(?:two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|hundred|thousand|"
    r"million|billion|trillion)\b|(?:a|one)\s+(?:hundred|thousand|million|billion))", re.I)

SOURCE_PHRASES = [
    r"according to", r"(?:a|the|one|this|that|another|recent|some|several|many) (?:study|studies|survey|poll|"
    r"paper|report|article|meta-?analysis|experiment|statistic|statistics)\b",
    r"\bstud(?:y|ies) (?:show|shows|showed|found|finds|suggest|suggests|indicate|indicates)",
    r"\bresearch (?:show|shows|showed|found|finds|suggests|indicates)", r"\b(?:source|sources|citation|cite|cited|"
    r"reference|references|sauce)\s*:", r"\bsource\b", r"\bcited\b", r"\bpublished (?:in|by)\b",
    r"\bwikipedia\b", r"\bpeer[- ]reviewed\b", r"\b(?:et al\.?|ibid)\b", r"\bdata (?:show|shows|showed|from)\b",
    r"\bfootnote\b", r"\[\d+\]", r"\bsee (?:here|this|the link|below|above)\b",
]
SOURCE_RE = re.compile("|".join(SOURCE_PHRASES), re.I)

HEDGE_PHRASES = [
    # concession / contrast
    r"although", r"even though", r"\bthough\b", r"\bwhile (?:it|this|that|i|there|you|he|she|they)\b",
    r"\bunless\b", r"\bexcept\b", r"\bexcept(?:ion|ions|ional)\b", r"\bexcept for\b", r"\bbar\b",
    r"\bbut then again\b", r"\bto be fair\b", r"\badmittedly\b", r"\bgranted\b", r"\bof course\b",
    r"\bthat said\b", r"\bhaving said that\b", r"\bnevertheless\b", r"\bnonetheless\b", r"\bhowever\b",
    r"\bin some cases\b", r"\bin certain cases\b", r"\bin most cases\b", r"\bnot always\b", r"\bnot necessarily\b",
    r"\bto some extent\b", r"\bto a (?:certain|large|small|degree)\b", r"\bin (?:some|certain) (?:ways|sense)\b",
    r"\bin a sense\b", r"\bfor the most part\b", r"\bmore or less\b", r"\bby and large\b",
    # epistemic hedges
    r"\bperhaps\b", r"\bmaybe\b", r"\bpossibly\b", r"\bprobably\b", r"\bpossible\b", r"\bpossibility\b",
    r"\blikely\b", r"\bunlikely\b", r"\barguably\b", r"\bapparently\b", r"\bseemingly\b", r"\bpresumably\b",
    r"\bsupposedly\b", r"\bsomewhat\b", r"\bfairly\b", r"\bgenerally\b", r"\btypically\b", r"\busually\b",
    r"\boften\b", r"\bsometimes\b", r"\boccasionally\b", r"\btend(?:s)? to\b", r"\bmight\b", r"\bmay\b",
    r"\bcould\b", r"\bseems?\b", r"\bappears?\b", r"\bsuggests?\b", r"\bsort of\b", r"\bkind of\b",
    r"\bi (?:think|believe|guess|suppose|feel|imagine|assume)\b", r"\bin my (?:opinion|view|experience)\b",
    r"\bimo\b", r"\bimho\b", r"\bit (?:seems|appears|looks) (?:like|that|as)\b", r"\bas far as i (?:know|can tell)\b",
    r"\bi (?:could|might|may) be wrong\b", r"\bif i (?:understand|recall|remember)\b", r"\bcorrect me\b",
    r"\bnot (?:sure|certain)\b", r"\bto my knowledge\b",
]
HEDGE_RE = re.compile("|".join(HEDGE_PHRASES), re.I)

ANALOGY_PHRASES = [
    r"\b(?:is|are|was|were|be|been|being|it's|its|that's|this is|what's|acts?|works?|feels?|looks?|sounds?|"
    r"behaves?|operates?|functions?|just|exactly|much|almost|kind of|sort of) like (?:a|an|the|someone|somebody|"
    r"something|how|when|if)\b",
    r"\blike (?:a|an) \w+", r"\bas (?:if|though)\b", r"\bas \w+ as (?:a|an|the)\b", r"\bsimilar(?:ly)? to\b",
    r"\banalog(?:y|ies|ous|ously)\b", r"\bmetaphor(?:s|ically)?\b", r"\bsimile\b", r"\bjust as\b",
    r"\bin the same way\b", r"\bthe same way\b", r"\bcompar(?:e|ed|es|ing|able) (?:it |this |that |them )?(?:to|with)\b",
    r"\bcomparison\b", r"\bequivalent to\b", r"\bcan be likened\b", r"\bresembles?\b", r"\bparallel(?:s)? (?:to|with|between)\b",
    r"\bthink of it (?:as|like)\b", r"\bit'?s the equivalent\b", r"\bthe (?:same|equivalent) (?:thing )?as\b",
]
ANALOGY_RE = re.compile("|".join(ANALOGY_PHRASES), re.I)

# Words that explicitly mark something as good or evil (moral vocabulary, not general sentiment).
# Three disjoint lists: positive moral judgement, negative moral judgement, and neutral moral framing.
MORAL_GOOD_RE = re.compile("|".join([
    r"\bright(?:eous|eousness)\b", r"(?<!by )\bvirtu(?:e|es|ous)\b", r"\bnoble\b", r"\bhonou?rable\b",
    r"\bbenevolent\b", r"\bsaint(?:s|ly)?\b", r"\bgood (?:person|people|human|humans|guy|guys)\b",
]), re.I)
MORAL_BAD_RE = re.compile("|".join([
    r"\b(?:im|a)moral(?:ity|ities|ly)?\b", r"\bunethical\b", r"\bevils?\b", r"\bevilly\b", r"\bwicked(?:ness)?\b",
    r"\bsin(?:s|ful|fully|ner|ners|ned)?\b", r"\bunjust(?:ly)?\b", r"\binjustices?\b", r"\bdishonou?rable\b",
    r"\bdeprav(?:ed|ity)\b", r"\bheinous\b", r"\batroc(?:ity|ities|ious)\b", r"\babhorrent\b", r"\bdespicable\b",
    r"\bdeplorable\b", r"\bbarbaric\b", r"\bvill(?:ain|ains|ainous|ainy)\b", r"\bmalicious\b", r"\bmalevolent\b",
    r"\bsinister\b", r"\bvile\b", r"\bmonstrous\b", r"\bcorrupt(?:ed|ion)?\b", r"\bbad (?:person|people|human|humans|guy|guys)\b",
]), re.I)
MORAL_FRAME_RE = re.compile("|".join([
    r"\bmoral(?:s|ly|ity|ities|ist|ists|ize|izing|istic)?\b", r"\bethic(?:s|al|ally)?\b", r"\bright and wrong\b",
]), re.I)
YEAR_FULL_RE = re.compile(r"(?:1[5-9]\d\d|20\d\d)")

FEATURE_NAMES = [
    "n_words", "n_chars", "n_numbers", "number_rate", "has_number", "n_urls", "has_url",
    "n_source_phrases", "has_source", "avg_word_len", "avg_sent_len", "n_hedges", "hedge_rate",
    "n_analogies", "has_analogy", "n_moral", "moral_rate", "has_moral",
    "n_moral_good", "moral_good_rate", "n_moral_bad", "moral_bad_rate", "n_moral_frame", "moral_frame_rate",
    "n_years", "year_rate",
]


def clean_comment(body: str | None) -> str:
    """Unescape stored HTML entities, drop quoted lines and delta marks."""
    text = html.unescape(html.unescape(body or ""))
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    return DELTA_MARK_RE.sub("", "\n".join(lines)).strip()


def extract(body: str | None) -> dict[str, float]:
    """Compute the text features for one comment body (raw, as stored)."""
    text = clean_comment(body)
    n_urls = len(MD_LINK_RE.findall(text)) + len(URL_RE.findall(MD_LINK_RE.sub(" ", text)))
    # Link text is kept as prose; bare URLs would distort word/sentence/number stats, so drop them.
    prose = URL_RE.sub(" ", MD_LINK_RE.sub(r"\1", text))

    words = WORD_RE.findall(prose)
    n_words = len(words)
    per100 = 100.0 / max(n_words, 1)
    sentences = [s for s in SENT_SPLIT_RE.split(prose) if WORD_RE.search(s)]

    nums = NUMBER_RE.findall(prose)
    n_years = sum(1 for n in nums if YEAR_FULL_RE.fullmatch(n))  # 1500-2099 standing alone
    n_numbers = len(nums) - n_years + len(NUMBER_WORD_RE.findall(prose))  # everything numeric except years
    n_source = len(SOURCE_RE.findall(prose))
    n_hedges = len(HEDGE_RE.findall(prose))
    n_analogies = len(ANALOGY_RE.findall(prose))
    n_good, n_bad = len(MORAL_GOOD_RE.findall(prose)), len(MORAL_BAD_RE.findall(prose))
    n_frame = len(MORAL_FRAME_RE.findall(prose))
    n_moral = n_good + n_bad + n_frame

    return {
        "n_words": n_words,
        "n_chars": len(prose),
        "n_numbers": n_numbers,
        "number_rate": n_numbers * per100,
        "has_number": int(n_numbers > 0),
        "n_urls": n_urls,
        "has_url": int(n_urls > 0),
        "n_source_phrases": n_source,
        "has_source": int(n_urls > 0 or n_source > 0),
        "avg_word_len": sum(map(len, words)) / n_words if n_words else 0.0,
        "avg_sent_len": n_words / len(sentences) if sentences else 0.0,
        "n_hedges": n_hedges,
        "hedge_rate": n_hedges * per100,
        "n_analogies": n_analogies,
        "has_analogy": int(n_analogies > 0),
        "n_moral": n_moral,
        "moral_rate": n_moral * per100,
        "has_moral": int(n_moral > 0),
        "n_moral_good": n_good,
        "moral_good_rate": n_good * per100,
        "n_moral_bad": n_bad,
        "moral_bad_rate": n_bad * per100,
        "n_moral_frame": n_frame,
        "moral_frame_rate": n_frame * per100,
        "n_years": n_years,
        "year_rate": n_years * per100,
    }


# --------------------------------------------------------------------------- #
# Word-level view (for the per-word attribution grid)
# --------------------------------------------------------------------------- #
_COMBINED_LINK_RE = re.compile(MD_LINK_RE.pattern + "|" + URL_RE.pattern, re.I)
_URL_MARK = ""


def annotate(body: str | None) -> dict:
    """Tokenize a comment into 'pixels' and record which tokens produce each feature.

    Mirrors extract() exactly (same prose, same regexes), so the counts agree:
        tokens: [{"t": text, "wlen": letters if it counts as a word else 0, "sent": sentence id or -1}]
        groups: {"numbers"|"hedges"|"analogies"|"sources": [[token idx, ...] per match]}
        n_words, n_sentences: as used by avg_word_len / avg_sent_len
    Links become single "[link]" tokens; markdown link text keeps its words, flagged as a source.
    """
    text = clean_comment(body)
    pieces, link_spans, pos, cur = [], [], 0, 0
    for m in _COMBINED_LINK_RE.finditer(text):
        pieces.append(text[pos:m.start()])
        cur += m.start() - pos
        if m.group(1) is not None:  # markdown link: keep its text
            pieces.append(m.group(1))
            link_spans.append((cur, cur + len(m.group(1))))
            cur += len(m.group(1))
        else:  # bare URL
            pieces.append(_URL_MARK)
            cur += 1
        pos = m.end()
    pieces.append(text[pos:])
    prose = "".join(pieces)

    nums = list(NUMBER_RE.finditer(prose))
    num_words = list(NUMBER_WORD_RE.finditer(prose))
    spans = []  # (start, end, text, wlen, kind)
    for m in WORD_RE.finditer(prose):
        if not any(n.start() < m.end() and m.start() < n.end() for n in nums):
            spans.append((m.start(), m.end(), m.group(), len(m.group()), "word"))
    for n in nums:  # "3rd" is one numeric pixel that still counts its letters as a word
        letters = sum(len(w.group()) for w in WORD_RE.finditer(n.group()))
        spans.append((n.start(), n.end(), n.group(), letters, "num"))
    for i, ch in enumerate(prose):
        if ch == _URL_MARK:
            spans.append((i, i + 1, "[link]", 0, "url"))
    spans.sort()

    # Sentences: same split as extract(); a segment counts only if it has a letter-word.
    bounds = [0] + [m.end() for m in SENT_SPLIT_RE.finditer(prose)]
    segs = [(bounds[i], bounds[i + 1] if i + 1 < len(bounds) else len(prose)) for i in range(len(bounds))]
    seg_has_word = [bool(WORD_RE.search(prose[a:b])) for a, b in segs]
    seg_id, k = [], 0
    for ok in seg_has_word:
        seg_id.append(k if ok else -1)
        k += ok

    def sent_of(start: int) -> int:
        for (a, b), sid in zip(segs, seg_id):
            if a <= start < b or (b == len(prose) and start >= a):
                return sid
        return -1

    tokens = [{"t": t, "wlen": wl, "sent": sent_of(s) if wl else -1, "kind": kind}
              for s, e, t, wl, kind in spans]

    def overlap(a: int, b: int) -> list[int]:
        return [i for i, (s, e, *_r) in enumerate(spans) if s < b and a < e]

    groups = {
        "numbers": [overlap(m.start(), m.end()) for m in nums if not YEAR_FULL_RE.fullmatch(m.group())]
                   + [overlap(m.start(), m.end()) for m in num_words],
        "years": [overlap(m.start(), m.end()) for m in nums if YEAR_FULL_RE.fullmatch(m.group())],
        "hedges": [overlap(m.start(), m.end()) for m in HEDGE_RE.finditer(prose)],
        "analogies": [overlap(m.start(), m.end()) for m in ANALOGY_RE.finditer(prose)],
        "moral_good": [overlap(m.start(), m.end()) for m in MORAL_GOOD_RE.finditer(prose)],
        "moral_bad": [overlap(m.start(), m.end()) for m in MORAL_BAD_RE.finditer(prose)],
        "moral_frame": [overlap(m.start(), m.end()) for m in MORAL_FRAME_RE.finditer(prose)],
        "sources": [overlap(m.start(), m.end()) for m in SOURCE_RE.finditer(prose)]
                   + [[i] for i, sp in enumerate(spans) if sp[4] == "url"]
                   + [overlap(a, b) for a, b in link_spans],
    }
    return {"tokens": tokens, "groups": groups,
            "n_words": sum(1 for t in tokens if t["wlen"]), "n_sentences": k}
