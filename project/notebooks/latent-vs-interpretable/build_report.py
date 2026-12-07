"""Build figures/latent_report.html: steps 4-5 (Qwen2.5-1.5B, frozen and fine-tuned, vs. interpretable features), self-contained.

Reads results/*.csv (4a-4c, step 5 fold 0), results/pc_table_L20.csv, and the 4d JSON
(project/data/processed/cmv-embeddings/<tag>/analysis/explore_L20.json). No external dependencies; open in a browser.

Usage (repo root):
    .venv/bin/python project/notebooks/latent-vs-interpretable/build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_features import OUT_DIR  # noqa: E402
from extract_embeddings import EMB_ROOT  # noqa: E402

RESULTS, FIGS = HERE / "results", HERE / "figures"
TAG, LAYER, FT_FOLD = "qwen2.5-1.5b", 20, 0


def records(path: Path) -> list[dict]:
    return json.loads(pd.read_csv(path).to_json(orient="records", double_precision=4))


def main() -> None:
    reg = pd.read_csv(OUT_DIR / "library_registry.csv").set_index("name")
    data = {
        "layer": LAYER,
        "delta": {fs: records(RESULTS / f"delta_comparison_{fs}.csv") for fs in ("library", "logreg20")},
        "probe": records(RESULTS / "probe_matrix.csv"),
        "coverage": records(RESULTS / "embedding_coverage.csv"),
        "split": records(RESULTS / "delta_split.csv"),
        "pcs": records(RESULTS / f"pc_table_L{LAYER}.csv"),
        "feature_desc": reg["description"].to_dict(),
        "ft": {"n": int(pd.read_parquet(EMB_ROOT / f"{TAG}-ft" / f"fold{FT_FOLD}" / "index.parquet").shape[0]),
               **{k: records(RESULTS / f"ft_fold{FT_FOLD}_{k}.csv") for k in ("delta", "probes", "coverage")}},
        "explore": json.loads((EMB_ROOT / TAG / "analysis" / f"explore_L{LAYER}.json").read_text()),
    }
    html = (HERE / "report_template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "latent_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
