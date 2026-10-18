"""s2_xsec --part g0 with the G0 sample pinned to the S3 a408 cache (HH-1208, ruling B of HH-1207).

`tw_daily.ingested_at` is NULL, so a live read of tw_daily[2015-01-01..2026-08-27] drifted from
content_sha256 b9a33d25... (586de10 T0) to e0fe0bbb... (HH-1206). s3_xsec.load_a408 cached the
aligned G0 panel on 2026-10-14 while the DB still hashed b9a33d25; this wrapper feeds that cache
to s2_xsec.main unchanged (same readings, criteria, K1 tol). Only the aligned `p` / `ex` used by
L-TWX01 and L-TWX04 are pinned; the L-TWX03 probe needs the pre-align panel, which the cache does
not hold, so it reads tw_daily live (its hash is recorded under a separate manifest key).

Usage: uv run python autoresearch/tw_pool_fix_triage/tools/s2_xsec_pin.py [--pin PATH] --part g0
"""
from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_xsec as s2x  # noqa: E402
from s2_xsec import common, verify_file  # noqa: E402

PIN = os.path.expanduser("~/.cache/twd_dat005/s3/a408_inputs.pkl")
PIN_SHA = "7fa3890097d7eb4d9afa7165d6f8072b7aa0749e5157a78dc26d3f6e1a92a623"
DAILY_KEY = f"tw_daily.bars[{s2x.G0_START}..{s2x.G0_DAILY_END}]"
DAILY_SHA = "b9a33d2592be974178f48780a5b0c14658fa24a7a5af5b34ba7783d1f01b359e"  # 586de10 T0


def load_g0_pinned() -> tuple:
    manifest = {"a408_inputs.pkl (s3_xsec.load_a408 cache, 2026-10-14)": verify_file(PIN, PIN_SHA)}
    d = pd.read_pickle(PIN)
    assert d["manifest"][DAILY_KEY] == DAILY_SHA == d["p"].meta["content_sha256"], "pin hash mismatch"
    for k in ("tw_xsec_exec_20260904_studyA.pkl", "tw_xsec_backfill_symbols_batch1.json"):
        assert d["manifest"][k] == {"tw_xsec_exec_20260904_studyA.pkl": s2x.STUDYA_SHA,
                                    "tw_xsec_backfill_symbols_batch1.json": s2x.BATCH1_SHA}[k], k
    manifest.update(d["manifest"])
    ex = {c: d["ex"][c] for c in (*s2x.EX_COLS, "px_last")}   # exactly what load_g0 returns
    orig_norm = common.norm_symbol
    common.norm_symbol = s2x.norm_symbol_7191bf7
    try:
        p_daily = common.load_daily_panels(s2x.G0_START, engine=common.get_engine(),
                                           end=s2x.G0_DAILY_END)
    finally:
        common.norm_symbol = orig_norm
    manifest[f"{DAILY_KEY} live, L-TWX03 probe only (unpinned)"] = p_daily.meta["content_sha256"]
    return d["p"], ex, manifest, p_daily


if __name__ == "__main__":
    s2x.load_g0 = load_g0_pinned
    s2x.main()
