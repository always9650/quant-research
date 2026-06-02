"""Aggregate kronos_forecast_ic.py jsonl → markdown report + TSV rows.

Reads kronos_ic_results.jsonl (one row per model×split×horizon), pivots into a
per-model comparison, applies the gate verdict, and prints:
  1. a markdown report body (paste into reports/kronos_001.md Section 3/4)
  2. TSV rows (append to data_kronos_results.tsv)

Gate (test split):
  PASS  if any horizon has ic_kronos >= 0.02 AND ic_edge > 0 AND mi_edge > 0
  WEAK  if ic_edge > 0 but ic_kronos in (0.005, 0.02)
  FAIL  otherwise (no_power / no edge over momentum)

Usage:
  uv run python tools/feature_diagnostics/kronos_ic_report.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "btcusdt_1min_kronos_forecast")
JSONL_GLOB = os.path.join(CAMP, "kronos_ic_results*.jsonl")

IC_STRONG = 0.02
IC_NOPOWER = 0.005


def load_rows(_unused=None):
    rows = []
    for path in sorted(glob.glob(JSONL_GLOB)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if not r.get("smoke", False):
                        rows.append(r)
    return rows


def verdict_for_model(model_rows):
    strong = any(
        r["ic_kronos"] >= IC_STRONG and r["ic_edge"] > 0 and r["mi_edge"] > 0
        for r in model_rows
    )
    weak = any(
        IC_NOPOWER < r["ic_kronos"] < IC_STRONG and r["ic_edge"] > 0
        for r in model_rows
    )
    if strong:
        return "Keep"      # passes gate
    if weak:
        return "Refine"    # marginal
    return "GateFail"


def main():
    rows = load_rows()
    if not rows:
        sys.exit(f"no non-smoke rows yet under {JSONL_GLOB}")

    models = ["mini", "small", "base"]
    horizons = sorted({r["horizon"] for r in rows})
    present = [m for m in models if any(r["model"] == m for r in rows)]

    print("## IC / oracle-MI gate — Kronos forecast-as-feature\n")
    meta = rows[0]
    print(
        f"Split: **{meta['split']}** · context_len={meta['context_len']} · "
        f"n_anchors≈{meta['n']} · pred_len=240 · momentum-null baseline\n"
    )

    # Per-model IC table
    for m in present:
        mr = [r for r in rows if r["model"] == m]
        mr.sort(key=lambda r: r["horizon"])
        params = mr[0]["params"]
        el = mr[0].get("elapsed_s", "?")
        print(f"\n### Kronos-{m} ({params}, {el}s)\n")
        print("| horizon | n | IC_kronos | IC_momentum | IC_edge | MI_kronos | MI_edge | dir_hit |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in mr:
            print(
                f"| {r['horizon']} | {r['n']} | {r['ic_kronos']:.4f} | "
                f"{r['ic_momentum']:.4f} | {r['ic_edge']:.4f} | "
                f"{r['mi_kronos']:.4f} | {r['mi_edge']:.4f} | {r['dir_hit']:.4f} |"
            )

    # Cross-model MI/IC trend at each horizon (capacity scaling)
    print("\n### Capacity scaling — MI_kronos & IC_kronos by model\n")
    print("| horizon | " + " | ".join(f"MI {m}" for m in present)
          + " | " + " | ".join(f"IC {m}" for m in present) + " |")
    print("|---:|" + "---:|" * (2 * len(present)))
    for h in horizons:
        mis, ics = [], []
        for m in present:
            r = next((x for x in rows if x["model"] == m and x["horizon"] == h), None)
            mis.append(f"{r['mi_kronos']:.3f}" if r else "-")
            ics.append(f"{r['ic_kronos']:.4f}" if r else "-")
        print(f"| {h} | " + " | ".join(mis) + " | " + " | ".join(ics) + " |")

    # Verdicts
    print("\n### Gate verdict per model\n")
    print("| model | params | best IC_kronos | best ic_edge | verdict |")
    print("|---|---|---:|---:|---|")
    tsv_lines = []
    for m in present:
        mr = [r for r in rows if r["model"] == m]
        best = max(mr, key=lambda r: r["ic_kronos"])
        v = verdict_for_model(mr)
        print(
            f"| {m} | {best['params']} | {best['ic_kronos']:.4f} "
            f"(h={best['horizon']}) | {best['ic_edge']:.4f} | {v} |"
        )
        # one TSV row per model (best horizon)
        tsv_lines.append(
            "\t".join(str(x) for x in [
                f"T001-{m}", "btcusdt_1min_kronos_forecast", m, best["params"],
                best["context_len"], best["split"], best["horizon"],
                best["ic_kronos"], best["ic_momentum"], best["ic_edge"],
                best["mi_kronos"], best["mi_edge"], best["dir_hit"],
                v, "reports/kronos_001.md",
            ])
        )

    print("\n### TSV rows (append to data_kronos_results.tsv)\n```")
    for ln in tsv_lines:
        print(ln)
    print("```")


if __name__ == "__main__":
    main()
