"""HH-830: daily inner-val portfolio returns behind the group-A rank readings (for the NAV figure).

Re-runs `e1_seed_sweep.score(..., "rank", research_hgb(s))` for 3 pools x 20 seeds with
`g2_meta.simulate`'s daily series captured (the T0 JSON only keeps the annualised fold means),
and checks that each captured run re-produces its T0 `value` exactly. Also writes the 0050
next-day V series over the same windows (the D1(a) comparator).

    uv run python autoresearch/hh830_e1_seed_noise/tools/nav_capture.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_seed_sweep as sw  # noqa: E402

OUT = os.path.join(sw.OUT_DIR, "nav_daily_rank.csv.gz")


def main() -> None:
    p, ex, unb, V_raw, W_raw, _ = sw.load_inputs()
    orig = sw.g2a.simulate
    cols, bench = {}, None
    for pool, fixes in sw.POOLS.items():
        d, _ = sw.hh790.build_stack(p, ex, unb, V_raw, W_raw, fixes)
        if bench is None:
            bench = d["V"]["0050"].reindex(sw.windows(d["dev"], "inner_val"))
        for s in sw.SEEDS:
            got: list = []

            def cap(*a, **k):
                r0, rot = orig(*a, **k)
                got.append(r0)
                return r0, rot
            sw.g2a.simulate = cap
            try:
                rk = sw.score(d, "rank", sw.research_hgb(s))
            finally:
                sw.g2a.simulate = orig
            t0 = json.load(open(os.path.join(sw.OUT_DIR, f"a_{pool}_s{s:02d}.json")))
            assert round(rk["median"], 4) == t0["value"], (pool, s, rk["median"], t0["value"])
            cols[f"{pool}_s{s:02d}"] = pd.concat(got)
            print(f"{pool} s{s:02d} ok {rk['median']:+.2f}", flush=True)
    df = pd.DataFrame(cols)
    df["bench_0050"] = bench.reindex(df.index)
    df.index.name = "date"
    df.round(8).to_csv(OUT)
    print(f"wrote {OUT} {df.shape}")


if __name__ == "__main__":
    main()
