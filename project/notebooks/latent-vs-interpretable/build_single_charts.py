"""Build two single-chart, self-contained HTML files for downstream use (from the connections report):

    figures/chart_concept_layers.html     where each named concept lives inside the LLM (probe R^2, feature x layer)
    figures/chart_model_directions.html   the LLM's top 10 principal components linked to the named features

Reads results/probe_matrix.csv and results/connections.json (run connect_features.py first).

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/build_single_charts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_connections_report import FAMILY_BLURB, FAMILY_ORDER, LABELS, records  # noqa: E402
from build_features import OUT_DIR  # noqa: E402
from connect_features import FAMILY  # noqa: E402

RESULTS, FIGS = HERE / "results", HERE / "figures"


def main() -> None:
    reg = pd.read_csv(OUT_DIR / "library_registry.csv").set_index("name")
    common = {"labels": LABELS, "desc": reg["description"].to_dict(),
              "family": {f: FAMILY[reg.loc[f, "group"]] for f in reg.index},
              "families": [{"name": f, "blurb": FAMILY_BLURB[f]} for f in FAMILY_ORDER]}
    conn = json.loads((RESULTS / "connections.json").read_text())
    shared = (HERE / "single_chart_common.html").read_text(encoding="utf-8")
    jobs = {
        "chart_concept_layers.html": ("single_chart_layers.html", {**common, "probe": records(RESULTS / "probe_matrix.csv")}),
        "chart_model_directions.html": ("single_chart_directions.html",
                                        {**common, "n": conn["n"],
                                         "configs": {k: v for k, v in conn["configs"].items() if not k.startswith("frozen_f0")}}),
    }
    FIGS.mkdir(exist_ok=True)
    for out_name, (tpl, data) in jobs.items():
        body = (HERE / tpl).read_text(encoding="utf-8")
        html = shared.replace("__BODY__", body).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
        title = body.split("<h1>", 1)[1].split("</h1>", 1)[0]
        html = html.replace("__TITLE__", title)
        out = FIGS / out_name
        out.write_text(html, encoding="utf-8")
        print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
