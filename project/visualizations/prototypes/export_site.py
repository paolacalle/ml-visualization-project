"""Export the prototype gallery as a standalone static site (for GitHub Pages or any static host).

The Claude artifact host wraps index.html in a page skeleton, so the source file has none. This script
adds the doctype, <head> and a small CSS reset, then copies js/ and data/ next to it.

    python project/visualizations/prototypes/export_site.py path/to/output_dir
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
RESET = ("<style>html,body{margin:0}img{max-width:100%}[hidden]{display:none!important}"
         ":root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}</style>")


def wrap(page: str) -> str:
    """Pages mark where their head ends with <!-- body -->; everything before it goes in <head>."""
    protocol_marker = "<!-- argument protocol -->"
    if protocol_marker in page:
        experiment = SOURCE.parents[1] / "llm_argumentative_experiment"
        protocol = json.dumps({
            "system": (experiment / "prompts/system_v3.txt").read_text(),
            "schema": (experiment / "schemas/extraction_v3.json").read_text(),
        }).replace("<", "\\u003c")
        page = page.replace(protocol_marker, f'<script type="application/json" id="argument-protocol">{protocol}</script>')
    head_end = page.index("<!-- body -->")
    head = page[:head_end].replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
    body = page[head_end:]
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
            f"{RESET}\n{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n")


def export(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for page in ("index.html", "deck.html"):
        (out / page).write_text(wrap((SOURCE / page).read_text()))
    for folder in ("js", "data", "css"):
        shutil.copytree(SOURCE / folder, out / folder, dirs_exist_ok=True)
    (out / ".nojekyll").write_text("")
    print(f"Exported to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: export_site.py OUTPUT_DIR")
    export(Path(sys.argv[1]).resolve())
