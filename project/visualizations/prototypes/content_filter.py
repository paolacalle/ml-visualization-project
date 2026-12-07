"""Keeps classroom-unfriendly text out of the examples the gallery shows.

Two lists:
- SENSITIVE: sexual content, sexual violence, slurs, self-harm. An example that mentions any of these anywhere
  in the text the page shows is left out entirely.
- DARK_TOPIC: disturbing subjects (Nazis, torture, terrorism...), checked in a post's title and text only.
- PROFANITY: swearing. Strong swearing keeps an example shown in full out of the gallery; mild words (hell,
  damn, crap) and any swearing in short hover previews of long discussions are masked instead (d***).

Aggregate statistics are never filtered; only which examples are picked for display.
"""

from __future__ import annotations

import re

SENSITIVE_WORDS = [
    r"sex", r"sexual\w*", r"sexy", r"porn\w*", r"rap(?:e|es|ed|ey|ing|ist|ists)", r"incest\w*", r"p(?:a)?edo\w*",
    r"molest\w*", r"masturbat\w*", r"penis\w*", r"vagina\w*", r"genital\w*", r"circumcis\w*", r"orgasm\w*",
    r"erotic\w*", r"prostitut\w*", r"hookers?", r"strippers?", r"fetish\w*", r"nudes?", r"nudity", r"naked",
    r"nsfw", r"bdsm", r"boobs?", r"tits", r"anal", r"bestiality", r"zoophil\w*", r"necrophil\w*", r"cannibal\w*",
    r"suicid\w*", r"kill (?:myself|yourself|themselves)", r"self[- ]harm\w*", r"nigg\w*", r"fag\w*", r"retard\w*",
    r"trann(?:y|ies)", r"cunts?", r"whores?", r"sluts?", r"dykes?", r"spics?", r"chinks?", r"kikes?", r"virgin\w*",
    r"condoms?", r"erections?", r"semen", r"sperm",
]
STRONG_PROFANITY_WORDS = [
    r"\w*fuck\w*", r"shit\w*", r"bullshit\w*", r"bitch\w*", r"asshole\w*", r"bastards?", r"dicks?", r"cocks?",
    r"wtf", r"stfu", r"douche\w*", r"twats?", r"wank\w*",
]
MILD_PROFANITY_WORDS = [r"ass(?:es)?", r"piss\w*", r"crap\w*", r"damn\w*", r"hell"]
# Disturbing topics, checked in titles and posts only (replies mention Hitler and the like in passing).
DARK_TOPIC_WORDS = [
    r"nazis?", r"hitler", r"isis", r"isil", r"tortur\w*", r"behead\w*", r"execution\w*", r"genocid\w*",
    r"eugenic\w*", r"euthanas\w*", r"mentally (?:handicapped|disabled|ill)", r"murder\w*", r"terroris\w*",
    r"massacre\w*", r"shooting\w*", r"school shoot\w*", r"lynch\w*", r"slavery",
    r"(?:is|are) a cancer", r"mental(?:ly)? ill\w*", r"idiots?", r"morons?", r"stupid",
]
DARK_TOPIC_RE = re.compile(r"\b(?:" + "|".join(DARK_TOPIC_WORDS) + r")\b", re.I)
SENSITIVE_RE = re.compile(r"\b(?:" + "|".join(SENSITIVE_WORDS) + r")\b", re.I)
STRONG_RE = re.compile(r"\b(?:" + "|".join(STRONG_PROFANITY_WORDS) + r")\b", re.I)
PROFANITY_RE = re.compile(r"\b(?:" + "|".join(STRONG_PROFANITY_WORDS + MILD_PROFANITY_WORDS) + r")\b", re.I)


def is_sensitive(*texts: str | None) -> bool:
    return any(SENSITIVE_RE.search(t or "") for t in texts)


def is_clean(*texts: str | None) -> bool:
    """True when none of the texts has a sensitive term or strong swearing (mild words are masked instead)."""
    return not any(SENSITIVE_RE.search(t or "") or STRONG_RE.search(t or "") for t in texts)


def topic_ok(title: str | None, post: str | None = "") -> bool:
    """True when the post's title and text have no swearing, sensitive terms or disturbing topics."""
    text = f"{title or ''} {post or ''}"
    return not (SENSITIVE_RE.search(text) or PROFANITY_RE.search(text) or DARK_TOPIC_RE.search(text))


def mask(text: str) -> str:
    """Replace each swear word with its first letter and asterisks."""
    return PROFANITY_RE.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), text)
