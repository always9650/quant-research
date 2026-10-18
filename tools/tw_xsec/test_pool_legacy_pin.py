#!/usr/bin/env python
"""HH-947 回歸：預設翻成修正池後，明寫 `LEGACY_POOL`／`same_track=False` 的舊池在**真實輸入**上逐位不變。

對照值 `pool_legacy_golden.json` 由翻轉前的程式碼（`frozen_at`，8ffdab5）以同一組 pin 住的輸入算出：
`tw_daily.bars`（`end=2026-09-04`）content `a1248da7…`＋`tw_xsec_exec.pkl` `9b6f5b19…`（TWD-DAT-005 S1 的輸入），
以及 strong_move 快取 `tw_strong_move_panels.pkl` `47848904…`。雜湊涵蓋 index、columns、dtype 與值。

  * `old`：PR 前的 `pool_mask(p, ex, d)`、`hygiene_mask()`、`locked_at_1300`、`board_regular_prev`、
    g3 `am_pool`、strong_move `signals` ＝ PR 後明寫舊池的同一呼叫
  * `fixed`：PR 前以 `fixes=` 明寫的修正池（TWD-DAT-005 s1_census 的建法）＝ PR 後的**預設**

需要 `Datas/` 鏡像（缺檔時 skip）；`tw_daily` 優先讀 TWD-DAT-005 的 scratch 快取（manifest 相符才用），否則連 DB 並以
`expect_content_sha256` pin 住。

執行：uv run python tools/tw_xsec/test_pool_legacy_pin.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import pytest                                         # noqa: E402

from modules.input_pin import verify_file             # noqa: E402
from tools.tw_strong_move import common as sm         # noqa: E402
from tools.tw_strong_move import g3_intraday_census as g3  # noqa: E402
from tools.tw_xsec import common as c                 # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "pool_legacy_golden.json").read_text())
START, END = "2015-01-01", "2026-09-04"
SCRATCH = os.path.expanduser("~/.cache/twd_dat005/inputs.pkl")
L = c.LEGACY_POOL


def need(path) -> None:
    if not os.path.exists(path):
        pytest.skip(f"需要 Datas/ 鏡像：{path}")


def h(df: pd.DataFrame) -> str:
    x = hashlib.sha256()
    x.update(str(list(df.index)).encode())
    x.update("|".join(map(str, df.columns)).encode())
    x.update(str(df.dtypes.unique().tolist()).encode())
    x.update(np.ascontiguousarray(df.to_numpy()).tobytes())
    return x.hexdigest()


def load_xsec():
    want = GOLDEN["xsec_inputs"]
    exec_path = REPO_ROOT / "Datas" / "tw_xsec_exec.pkl"
    need(exec_path)
    verify_file(str(exec_path), want["tw_xsec_exec.pkl"])
    if os.path.exists(SCRATCH):
        d = pd.read_pickle(SCRATCH)
        if d["manifest"] == want:
            return d["p"], d["ex"]
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.g0_census import align
    p = c.load_daily_panels(START, engine=c.get_engine(), end=END,
                            expect_content_sha256=want["tw_daily.bars"])
    exec_df = pd.read_pickle(exec_path)
    p, ex = align(p, to_panels(exec_df))
    return p, c.attach_px_last(ex, p, source=exec_df)


def legacy_hashes(p, ex, xsec: bool) -> dict:
    out = {f"pool_mask/{d}": h(c.pool_mask(p, ex, d, fixes=L)) for d in c.POOL_DEFS}
    out["hygiene_mask"] = h(p.hygiene_mask(L))
    out["locked_at_1300"] = h(c.locked_at_1300(p, ex, same_track=False))
    out.update({f"signals/{k}": h(v) for k, v in sm.signals(p, ex, same_track=False).items()})
    if xsec:
        out["board_regular_prev/aprime/100/20/10"] = h(
            c.board_regular_prev(p, ex, 100, 20, 10, "aprime", fixes=L))
        out["am_pool"] = h(g3.am_pool(p, ex, fixes=L))
    return out


def test_xsec_legacy_and_default():
    p, ex = load_xsec()
    want = GOLDEN["xsec"]
    got = legacy_hashes(p, ex, xsec=True)
    got.update({"fixed/pool_mask/aprime": h(c.pool_mask(p, ex, "aprime")),
                "fixed/pool_mask/legacy": h(c.pool_mask(p, ex, "legacy")),
                "fixed/hygiene_mask": h(p.hygiene_mask(c.HYGIENE_FIXES, c.px_last_aligned(p, ex))),
                "fixed/am_pool": h(g3.am_pool(p, ex)),
                "fixed/locked_at_1300": h(c.locked_at_1300(p, ex)),
                "fixed/signals/gain1300": h(sm.signals(p, ex)["gain1300"])})
    bad = sorted(k for k in want if got.get(k) != want[k])
    assert set(got) == set(want) and not bad, f"逐位不相等：{bad}"


def test_strong_move_cache_legacy():
    want = GOLDEN["strong_move_inputs"]["tw_strong_move_panels.pkl"]
    need(sm.DEFAULT_CACHE)
    p, ex = sm.load_panels(cache_sha256=want)
    got = legacy_hashes(p, ex, xsec=False)
    bad = sorted(k for k in GOLDEN["strong_move"] if got.get(k) != GOLDEN["strong_move"][k])
    assert set(got) == set(GOLDEN["strong_move"]) and not bad, f"逐位不相等：{bad}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    skipped = 0
    for t in tests:
        try:
            t()
        except pytest.skip.Exception as e:
            skipped += 1
            print("SKIP", t.__name__, e)
            continue
        print("PASS", t.__name__)
    print(f"{len(tests) - skipped} passed, {skipped} skipped")
