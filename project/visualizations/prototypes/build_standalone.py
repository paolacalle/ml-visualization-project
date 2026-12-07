"""Bundle deck.html into one self-contained HTML file that opens offline by double-clicking.

Inlines the stylesheets, D3 (vendor/d3-7.9.0.min.js), every script, and the data files the live slides load.
Data scripts keep their data-src attribute, so H.loadScript() finds them already on the page and skips the fetch.
Only the Google Fonts link stays external; offline, the page falls back to system fonts.

    python project/visualizations/prototypes/build_standalone.py [OUTPUT.html]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from export_site import wrap

SOURCE = Path(__file__).resolve().parent
DEFAULT_OUT = SOURCE.parent / "presentation" / "what-changes-a-mind.html"
D3_CDN = "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"


def script_text(text: str) -> str:
    """Make text safe inside <script>…</script> (a literal "</script" would end the element early)."""
    return text.replace("</script", "<\\/script")


def inline_styles(page: str) -> str:
    def replace(match: re.Match) -> str:
        return f"<style>\n{(SOURCE / match.group(1)).read_text()}\n</style>"
    return re.sub(r'<link rel="stylesheet" href="(css/[^"]+)">', replace, page)


def inline_scripts(page: str) -> str:
    def replace(match: re.Match) -> str:
        src = match.group(1)
        path = SOURCE / "vendor" / "d3-7.9.0.min.js" if src == D3_CDN else SOURCE / src
        return f"<script>\n{script_text(path.read_text())}\n</script>"
    return re.sub(r'<script src="([^"]+)"></script>', replace, page)


def data_names(page: str) -> list[str]:
    names: list[str] = []
    for group in re.findall(r'data-data="([^"]+)"', page):
        names += [n for n in group.split() if n not in names]
    return names


def inline_data(page: str, names: list[str]) -> str:
    """Put the data scripts before the first page script, as H.loadScript would have added them."""
    blocks = "".join(f'<script data-src="data/{name}.js">\n{script_text((SOURCE / "data" / f"{name}.js").read_text())}\n</script>\n'
                     for name in names)
    marker = f'<script src="{D3_CDN}"></script>'
    return page.replace(marker, blocks + marker, 1)


def build(out: Path) -> None:
    page = (SOURCE / "deck.html").read_text()
    page = inline_data(page, data_names(page))
    page = inline_scripts(inline_styles(page))
    leftovers = re.findall(r'(?<!data-)(?:src|href)="(?:css|js|data)/[^"]+"', page)
    if leftovers:
        sys.exit(f"Not inlined: {leftovers}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(wrap(page))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUT)
