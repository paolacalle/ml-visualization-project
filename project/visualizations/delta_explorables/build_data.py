"""Build data.js for the delta explorables from teammates' committed results.

Every number is read from a file at a named git ref (saved notebook outputs, a results CSV,
a README table), never retyped by hand, and data.js records the commit each one came from.

Run from the repository root after fetching the branches listed in SOURCES:

    git fetch origin main dev/trace-delta-path logical-fallacy-classifier
    python project/visualizations/delta_explorables/build_data.py

Only the standard library is needed (no pandas/lxml), so any Python 3.10+ works.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "data.js"

SOURCES = {
    "timing": ("origin/main",
               "project/notebooks/linguistic-features/timing/reply_delay_delta_curve.ipynb"),
    "length": ("origin/main",
               "project/notebooks/paired-argument-length/paired_argument_length.ipynb"),
    "strategies": ("origin/dev/trace-delta-path",
                   "project/notebooks/linguistic-features/strategies/paired_linguistic_strategies.ipynb"),
    "fallacy_csv": ("origin/logical-fallacy-classifier",
                    "project/notebooks/fallacy-analysis/results/fallacy_delta_univariate.csv"),
    "fallacy_readme": ("origin/logical-fallacy-classifier",
                       "project/notebooks/fallacy-analysis/README.md"),
}

# Pair features to show, keyed by the label in Paola's table, with plain-language descriptions.
PAIR_FEATURES = {
    "Direct start": "Starts with So, Then, And, But or Or",
    "1st person pl.": "We, us, our",
    "Factuality": "In fact, actually, the truth is",
    "1st person": "I, me, my",
    "Direct question": "Questions that start with what, why, how",
    "2nd person": "You, your",
    "Net positive sentiment": "Positive minus negative tone",
    "Courtesy markers": "Please, thanks, sorry, deference",
    "Hedges per 100 words": "Hedging words per 100 words",
    "OP–reply semantic similarity": "Closeness in meaning to the original post",
    "sentiment_negative": "Negative tone",
}
PAIR_LABELS = {"sentiment_negative": "Negative sentiment",
               "OP–reply semantic similarity": "Similarity to the OP",
               "1st person pl.": "First person plural",
               "1st person": "First person singular",
               "2nd person": "Second person"}

FALLACY_SAMPLE_SIZE = 40_954      # README, "Sample": comments analyzed
FALLACY_DELTA_COMMENTS = 7_155    # README, "Sample": OP-delta comments in that sample


class TableParser(HTMLParser):
    """Collect every <table> in an HTML string as a list of rows of cell text."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._row: list[str] | None = None
        self._cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = ""

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(self._cell.strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell += data


def git_show(ref: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{ref}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def commit_of(ref: str) -> str:
    return subprocess.run(["git", "rev-parse", "--short", ref], check=True,
                          capture_output=True, text=True).stdout.strip()


def notebook_tables(notebook_json: str) -> list[list[list[str]]]:
    tables = []
    for cell in json.loads(notebook_json)["cells"]:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", ""))
            if "<table" in html:
                parser = TableParser()
                parser.feed(html)
                tables.extend(parser.tables)
    return tables


def notebook_text(notebook_json: str) -> str:
    chunks = []
    for cell in json.loads(notebook_json)["cells"]:
        for output in cell.get("outputs", []):
            chunks.append("".join(output.get("text", "")))
    return "\n".join(chunks)


def multiindex_rows(table: list[list[str]], n_values: int) -> list[dict]:
    """Rows of a pandas two-level-index table: the outer label only appears on its first row."""
    columns = table[0][-n_values:]
    rows, outer = [], None
    for cells in table[2:]:
        if len(cells) < n_values + 1:
            continue
        if len(cells) >= n_values + 2:
            outer = cells[-n_values - 2]
        values = dict(zip(columns, cells[-n_values:]))
        rows.append({"outer": outer, "inner": cells[-n_values - 1], **values})
    return rows


def as_number(text: str) -> float | None:
    return None if text in ("", "NaN") else float(text)


def build_timing(notebook_json: str) -> dict:
    table = next(t for t in notebook_tables(notebook_json) if "95% CI lower (%)" in t[0])
    rows = [r for r in multiindex_rows(table, 5) if r["outer"] == "From opening"]
    bins = [{"label": r["inner"], "replies": int(r["replies"]), "deltas": int(r["deltas"]),
             "rate": float(r["Delta rate (%)"]), "lo": float(r["95% CI lower (%)"]),
             "hi": float(r["95% CI upper (%)"])} for r in rows]
    auc_table = next(t for t in notebook_tables(notebook_json) if "roc_auc" in t[0])
    continuous = next(r for r in auc_table if r[0].startswith("Continuous"))
    return {"bins": bins, "delay_only_auc": float(continuous[1]),
            "replies": sum(b["replies"] for b in bins), "deltas": sum(b["deltas"] for b in bins)}


def build_length(notebook_json: str) -> dict:
    match = re.search(r"Shorter opening win share: ([\d.]+)% \(95% discussion-bootstrap interval "
                      r"([\d.]+)%–([\d.]+)%\)", notebook_text(notebook_json))
    shorter, lo, hi = (float(g) for g in match.groups())
    return {"rate": round(100 - shorter, 2), "lo": round(100 - hi, 2), "hi": round(100 - lo, 2)}


def strategy_rows(notebook_json: str) -> dict[tuple[str, str], dict]:
    found = {}
    for table in notebook_tables(notebook_json):
        if "winner_higher_rate" not in table[0] or "discussions" in table[0]:
            continue  # skip the per-topic tables, which add a discussions column
        for row in multiindex_rows(table, 12):
            found[(row["outer"], row["inner"])] = row
    return found


def pair_estimate(row: dict) -> dict:
    return {"rate": round(100 * as_number(row["winner_higher_rate"]), 2),
            "lo": round(100 * as_number(row["winner_higher_ci_low"]), 2),
            "hi": round(100 * as_number(row["winner_higher_ci_high"]), 2),
            "n": int(row["non_ties"]), "pairs": int(row["complete_pairs"])}


def build_pairs(strategies_json: str, length: dict) -> dict:
    rows = strategy_rows(strategies_json)
    features = [{"key": key, "label": PAIR_LABELS.get(key, key), "desc": desc,
                 "all": pair_estimate(rows[("All training pairs", key)]),
                 "matched": pair_estimate(rows[("Within 50 words", key)])}
                for key, desc in PAIR_FEATURES.items()]
    any_feature = features[0]
    return {"features": features, "length": length,
            "all_pairs": any_feature["all"]["pairs"], "matched_pairs": any_feature["matched"]["pairs"]}


def readme_table(readme: str, first_header: str) -> list[list[str]]:
    lines = readme.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_header}"))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def delta_rate_given_flag(p_flag_delta: float, p_flag_no_delta: float, flagged: bool) -> float:
    """Bayes: P(delta | flagged or not) inside the analyzed sample."""
    base = FALLACY_DELTA_COMMENTS / FALLACY_SAMPLE_SIZE
    p_delta = p_flag_delta if flagged else 1 - p_flag_delta
    p_none = p_flag_no_delta if flagged else 1 - p_flag_no_delta
    return 100 * p_delta * base / (p_delta * base + p_none * (1 - base))


def build_fallacy(csv_text: str, readme: str) -> dict:
    records = list(csv.DictReader(io.StringIO(csv_text)))
    ors = [{"name": r["fallacy"], "raw": float(r["raw_or"]), "raw_lo": float(r["raw_or_lo"]),
            "raw_hi": float(r["raw_or_hi"]), "adj": float(r["adj_or"]), "adj_lo": float(r["adj_or_lo"]),
            "adj_hi": float(r["adj_or_hi"]), "holm_p": float(r["adj_p_holm"])} for r in records]
    any_row = next(r for r in records if r["fallacy"] == "any fallacy")
    p_delta, p_none = float(any_row["flagged_delta"]), float(any_row["flagged_no_delta"])
    quartiles = [{"label": q[0], "flag_rate": float(q[1].rstrip("%")),
                  "not_flagged": float(q[2].rstrip("%")), "flagged": float(q[3].rstrip("%"))}
                 for q in readme_table(readme, "Length quartile")]
    return {"overall": {"flagged": round(delta_rate_given_flag(p_delta, p_none, True), 1),
                        "not_flagged": round(delta_rate_given_flag(p_delta, p_none, False), 1)},
            "quartiles": quartiles, "odds_ratios": ors,
            "comments": FALLACY_SAMPLE_SIZE, "delta_comments": FALLACY_DELTA_COMMENTS}


def main() -> None:
    files = {name: git_show(ref, path) for name, (ref, path) in SOURCES.items()}
    data = {
        "timing": build_timing(files["timing"]),
        "pairs": build_pairs(files["strategies"], build_length(files["length"])),
        "fallacy": build_fallacy(files["fallacy_csv"], files["fallacy_readme"]),
        "sources": {name: {"ref": ref, "commit": commit_of(ref), "path": path}
                    for name, (ref, path) in SOURCES.items()},
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    OUT_PATH.write_text(f"window.VIZ_DATA = {json.dumps(data, ensure_ascii=False, indent=1)};\n")
    print(f"Wrote {OUT_PATH} from commits "
          f"{', '.join(sorted({s['commit'] for s in data['sources'].values()}))}")


if __name__ == "__main__":
    main()
