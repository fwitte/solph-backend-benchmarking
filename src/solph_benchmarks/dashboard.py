# -*- coding: utf-8 -*-

"""Write an offline dashboard (one self-contained HTML file) for a
benchmark result folder.

Usage::

    solph-bench-dashboard results/<run>    # -> results/<run>/dashboard.html

The page has no external dependencies (no CDN, no fetch): data, CSS and
JavaScript are inlined, so it opens from the file system in any browser.

SPDX-License-Identifier: MIT
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).resolve().parent / "dashboard_template.html"


def _clean(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def collect(result_dir):
    result_dir = Path(result_dir)
    df = pd.read_csv(result_dir / "overview.csv")
    rows = [
        {k: _clean(v) for k, v in rec.items()}
        for rec in df.to_dict(orient="records")
    ]
    steps = {}
    for path in sorted((result_dir / "runs").glob("*.json")):
        data = json.loads(path.read_text())
        ok = [r for r in data["repeats"] if "failed" not in r]
        if ok and "steps" in ok[0]:
            spec = data["spec"]
            key = "|".join(
                [spec["case"], spec["size"], spec["backend"], spec["variant"]]
            )
            steps[key] = [
                {"step": s["step"], "objective": s["objective"], **s["times"]}
                for s in ok[0]["steps"]
            ]
    env = []
    md = result_dir / "overview.md"
    if md.exists():
        env = [
            line[2:]
            for line in md.read_text().splitlines()
            if line.startswith("- Python") or line.startswith("- oemof")
        ]
        generated = next(
            (
                line
                for line in md.read_text().splitlines()
                if line.startswith("Generated")
            ),
            "",
        )
    else:
        generated = ""
    return {
        "rows": rows,
        "steps": steps,
        "env": env,
        "generated": generated,
        "folder": result_dir.name,
    }


def write(result_dir, out=None):
    data = collect(result_dir)
    html = TEMPLATE.read_text()
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", payload)
    out = Path(out) if out else Path(result_dir) / "dashboard.html"
    out.write_text(html)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(write(args.result_dir, args.out))


if __name__ == "__main__":
    main()
