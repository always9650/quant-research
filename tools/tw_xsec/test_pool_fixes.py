#!/usr/bin/env python
"""HH-775 池修正旗標與輸入 pin 的回歸測試（合成資料，不讀 `Datas/`、不連 DB）。

涵蓋：

  1. **舊池明寫後逐位不變**：`pool_mask(fixes=LEGACY_POOL)`、`locked_at_1300(same_track=False)`、
     `hygiene_mask(LEGACY_POOL)`、strong_move `signals(same_track=False)` 與 `board_change_intraday` 的預設，
     等於改動前的公式（本檔內逐字抄一份當對照）；真實輸入的逐位 pin 在 `test_pool_legacy_pin.py`
  1b. **預設＝修正池**（HH-947）：`pool_mask` 預設＝`DEFAULT_FIXES[pool_def]`、`locked_at_1300`／`signals`
     預設 same_track、`am_pool` 預設兩項；`hygiene_mask` 沒有預設；`pin_kw` 的關鍵字蓋過呼叫端
  2. 三個修正旗標各自只換一項，且與原始量測腳本的定義一致：
     `turnover_raw`＝TWD-DAT-002 `s5_turnover_term.pool(px_turn=px_last)`（fixT）、
     `floor_raw_prev`＝`s3_displacement.pool_variant(prev=True)`（fixB）、
     `lock_same_track`＝TWD-LBL-005 `s1_track_displacement.locked(den=px_last.shift(1))`，
     **但 t-1 取 tw_daily 網格**（先 reindex 到 `raw_close` 再 shift，與 s3／s5 同）；s1 在 1min 網格 shift，
     在 exec-only 日（有 1min bar、tw_daily 無列）的次日兩者不同——真實資料 2019-01～2026-09 共 6 天、97 個 locked 格（HH-789）。
     合成資料兩網格相同所以逐位相等；`test_lock_same_track_skips_exec_only_day` 釘住現行網格
  3. 防呆：缺 `px_last` → KeyError；未知旗標 → ValueError；`lock_same_track` 配 legacy → ValueError
  4. `modules/input_pin.py`：檔案 pin（全長／前綴／`"frozen"`／過短）、內容雜湊與列序無關
  5. `load_daily_panels` 的 `meta['content_sha256']` 與 `expect_content_sha256`

執行：uv run python tools/tw_xsec/test_pool_fixes.py
"""
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

from modules import input_pin as ip               # noqa: E402
from tools.tw_strong_move import common as sm     # noqa: E402
from tools.tw_xsec import common as c             # noqa: E402
from tools.tw_xsec import derive_min_close_panel as dmc  # noqa: E402
from tools.tw_xsec.test_common import (SENTINEL_ENGINE, raw_rows,  # noqa: E402
                                       read_sql_stub)


def synth(seed=0, T=80, N=12):
    """寬表 Panels + ex；raw_close 與 px_last 刻意不同軌（差一個逐檔常數＋雜訊）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T, name="Date")
    cols = pd.Index([f"{1000 + i}" for i in range(N)], name="sym")
    base = rng.uniform(3, 60, N)
    walk = np.exp(np.cumsum(rng.normal(0, 0.03, (T, N)), axis=0))
    raw = pd.DataFrame(base * walk, idx, cols)
    vol = pd.DataFrame(rng.uniform(2e5, 3e6, (T, N)), idx, cols)
    vol[vol < 4e5] = 0.0
    px_last = raw * rng.uniform(0.85, 1.15, N) * (1 + rng.normal(0, 0.01, (T, N)))
    px_last = px_last.mask(rng.random((T, N)) < 0.03)
    p = c.Panels(raw_close=raw, raw_high=raw * 1.02, raw_low=raw * 0.98, volume=vol,
                 adj_close=raw * 0.9, adj_open=raw * 0.9)
    p1300 = raw.shift(1) * (1 + rng.choice([0.0, 0.02, 0.096, 0.1], (T, N)))
    ex = {"vw30": raw.where(rng.random((T, N)) > 0.02), "vw15": raw, "vwpc": raw,
          "v_day": vol.where(vol > 0), "p1300": p1300,
          "hi1300": p1300 * rng.choice([1.0, 1.0, 1.05], (T, N)), "px_last": px_last}
    return p, ex


# ── 改動前的公式，逐字抄自 fa658da 的 tools/tw_xsec/common.py ─────────────────
def old_hygiene(p):
    liq = (p.volume * p.raw_close).rolling(c.LIQ_WINDOW).median()
    return (p.volume.gt(0) & p.raw_close.ge(c.MIN_PRICE) & liq.ge(c.MIN_LIQ_TWD)
            & p.raw_return.notna())


def old_locked(p, ex):
    up = ex["p1300"] / p.raw_close.shift(1) - 1.0
    return (up.ge(c.LIMIT_UP_PCT) & ex["p1300"].ge(ex["hi1300"] * 0.999)).fillna(False)


def old_pool(p, ex, pool_def):
    ok = old_hygiene(p) & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    if pool_def == "aprime":
        ok = ok & c.bar_complete_mask(ex) & ~old_locked(p, ex)
    return ok


# ── 原始量測腳本的修正定義（TWD-DAT-002 s3/s5、TWD-LBL-005 s1） ────────────────
def ref_pool(p, ex, px_floor, px_turn, den_lock):
    liq = (p.volume * px_turn).rolling(c.LIQ_WINDOW).median()
    hyg = (p.volume.gt(0) & px_floor.ge(c.MIN_PRICE) & liq.ge(c.MIN_LIQ_TWD)
           & p.raw_return.notna())
    ok = hyg & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    up = ex["p1300"] / den_lock - 1.0
    lk = (up.ge(c.LIMIT_UP_PCT) & ex["p1300"].ge(ex["hi1300"] * 0.999)).fillna(False)
    return ok & c.bar_complete_mask(ex) & ~lk


def test_legacy_pin_unchanged():
    L = c.LEGACY_POOL
    for seed in range(5):
        p, ex = synth(seed)
        for pd_ in c.POOL_DEFS:
            assert c.pool_mask(p, ex, pd_, fixes=L).equals(old_pool(p, ex, pd_)), (seed, pd_)
        assert c.locked_at_1300(p, ex, same_track=False).equals(old_locked(p, ex))
        assert p.hygiene_mask(L).equals(old_hygiene(p))
        pre = ex["p1300"]
        assert c.board_change_intraday(p, pre).equals(pre / p.raw_close.shift(1) - 1.0)
        assert sm.signals(p, ex, same_track=False)["gain1300"].equals(
            ex["p1300"] / p.raw_close.shift(1) - 1.0)


def test_defaults_are_corrected():
    from tools.tw_strong_move import g3_intraday_census as g3
    assert c.DEFAULT_FIXES == {"aprime": c.POOL_FIXES, "legacy": c.HYGIENE_FIXES}
    p, ex = synth(6)
    px = c.px_last_aligned(p, ex)
    for pd_ in c.POOL_DEFS:
        got = c.pool_mask(p, ex, pd_)
        assert got.equals(c.pool_mask(p, ex, pd_, fixes=c.DEFAULT_FIXES[pd_])), pd_
        assert not got.equals(c.pool_mask(p, ex, pd_, fixes=c.LEGACY_POOL)), pd_
    assert c.locked_at_1300(p, ex).equals(c.locked_at_1300(p, ex, same_track=True))
    assert sm.signals(p, ex)["gain1300"].equals(ex["p1300"] / px.shift(1) - 1.0)

    ex = {**ex, "pmid_a": ex["vw30"]}                     # g3 am_pool 多讀一欄；合成資料借 vw30 的缺值型態
    tail = (ex["vw30"].notna() & ex["vwpc"].notna() & ex["pmid_a"].notna()
            & c.bar_complete_mask(ex) & g3.am_move(ex).lt(g3.LIMIT_UP))

    def am_ref(turn, floor):                               # g3 am_pool 原式，兩項換軌
        liq = turn.rolling(c.LIQ_WINDOW).median()
        return p.volume.gt(0) & floor.ge(c.MIN_PRICE) & liq.ge(c.MIN_LIQ_TWD) & tail

    assert g3.am_pool(p, ex).equals(am_ref(p.volume * px, px.shift(1)))
    assert g3.am_pool(p, ex, fixes=c.LEGACY_POOL).equals(am_ref(p.turnover, p.raw_close))
    try:
        p.hygiene_mask()
        raise AssertionError("hygiene_mask() 不該有預設")
    except TypeError:
        pass
    pinned = c.pin_kw(c.pool_mask, fixes=c.POOL_FIXES)
    assert pinned(p, ex, "aprime", fixes=c.LEGACY_POOL).equals(c.pool_mask(p, ex, "aprime"))


def test_each_fix_matches_reference():
    p, ex = synth(1)
    raw, px = p.raw_close, ex["px_last"]
    cases = {
        ("turnover_raw",): (raw, px, raw.shift(1)),
        ("floor_raw_prev",): (px.shift(1), raw, raw.shift(1)),
        ("lock_same_track",): (raw, raw, px.shift(1)),
        c.POOL_FIXES: (px.shift(1), px, px.shift(1)),
    }
    for fixes, (fl, tu, den) in cases.items():
        got = c.pool_mask(p, ex, "aprime", fixes=fixes)
        assert got.equals(ref_pool(p, ex, fl, tu, den)), fixes
        assert not got.equals(c.pool_mask(p, ex, "aprime", fixes=c.LEGACY_POOL)), \
            f"{fixes} 在合成資料上沒有作用"


def test_lock_same_track_skips_exec_only_day():
    """px_last 多一個 raw_close 沒有的日期 D：t-1 跳過 D（tw_daily 網格），不同於 s1 的 1min 網格。"""
    p, ex = synth(5)
    idx = p.raw_close.index
    k = next(i for i in range(30, len(idx)) if idx[i].dayofweek == 0)   # 週一，D＝前一個週日
    d = idx[k] - pd.Timedelta(days=1)
    prev_px = ex["px_last"].loc[idx[k - 1]]
    p1300, hi1300 = ex["p1300"].copy(), ex["hi1300"].copy()
    p1300.loc[idx[k]] = hi1300.loc[idx[k]] = prev_px     # 對 tw_daily t-1 漲 0%：不鎖
    px_full = pd.concat([ex["px_last"], (prev_px / 1.2).to_frame(d).T]).sort_index()
    ex2 = {**ex, "p1300": p1300, "hi1300": hi1300, "px_last": px_full}   # 對 D 漲 20%：s1 會鎖

    prev = c.same_track_prev_close(p, ex2)
    assert prev.index.equals(idx) and prev.loc[idx[k]].equals(prev_px)
    got = c.locked_at_1300(p, ex2, same_track=True)
    assert not got.loc[idx[k]].any()
    up_s1 = p1300 / px_full.shift(1).reindex(idx) - 1.0
    s1 = (up_s1.ge(c.LIMIT_UP_PCT) & p1300.ge(hi1300 * 0.999)).fillna(False)
    assert s1.loc[idx[k]].sum() == prev_px.notna().sum() > 0
    differ = got.ne(s1).any(axis=1)
    assert list(differ[differ].index) == [idx[k]]
    assert c.pool_mask(p, ex2, "aprime", fixes=("lock_same_track",)).equals(
        ref_pool(p, ex2, p.raw_close, p.raw_close, px_full.reindex(idx).shift(1)))


def test_same_track_signals_and_board():
    p, ex = synth(2)
    a, b = sm.signals(p, ex, same_track=False), sm.signals(p, ex, same_track=True)
    assert b["gain1300"].equals(ex["p1300"] / ex["px_last"].shift(1) - 1.0)
    assert all(a[k].equals(b[k]) for k in a if k != "gain1300")
    st = c.board_change_intraday(p, ex["p1300"], prev_close=c.same_track_prev_close(p, ex))
    assert st.equals(b["gain1300"]) and st.attrs["known_at"] == "intraday_1300_t"


def test_guards():
    p, ex = synth(3)
    no_px = {k: v for k, v in ex.items() if k != "px_last"}
    c.pool_mask(p, no_px, "aprime", fixes=c.LEGACY_POOL)  # 舊池不需要 px_last
    sm.signals(p, no_px, same_track=False)
    for call in (lambda: c.pool_mask(p, no_px, "aprime", fixes=("turnover_raw",)),
                 lambda: c.pool_mask(p, no_px, "aprime"),  # 預設＝修正池：缺 px_last 要大聲失敗
                 lambda: sm.signals(p, no_px, same_track=True),
                 lambda: sm.signals(p, no_px)):
        try:
            call()
            raise AssertionError("缺 px_last 應該 KeyError")
        except KeyError:
            pass
    for call in (lambda: p.hygiene_mask(("turnover_raw",)),        # 有修正卻沒給 px_last
                 lambda: p.hygiene_mask(("lock_same_track",), ex["px_last"])):
        try:
            call()
            raise AssertionError("hygiene_mask 應該 ValueError")
        except ValueError:
            pass
    for kw in ({"fixes": ("nope",)}, {"pool_def": "legacy", "fixes": ("lock_same_track",)}):
        try:
            c.pool_mask(p, ex, **{"pool_def": "aprime", **kw})
            raise AssertionError(f"{kw} 應該 ValueError")
        except ValueError:
            pass


def test_attach_px_last():
    p, ex = synth(4)
    long = ex["px_last"].stack().rename("px_last").reset_index()
    long.columns = ["d", "sym", "px_last"]
    got = c.attach_px_last({k: v for k, v in ex.items() if k != "px_last"}, p, long)
    exp = ex["px_last"].reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    assert np.allclose(got["px_last"].to_numpy(), exp.to_numpy(), equal_nan=True)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "tw_min_close_panel.pkl")
        pd.to_pickle({"last": ex["px_last"], "first": ex["px_last"]}, f)
        sha = ip.file_sha256(f)
        got = c.attach_px_last({}, p, f, sha256=sha[:12])
        assert np.allclose(got["px_last"].to_numpy(), exp.to_numpy(), equal_nan=True)


def test_input_pin():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "tw_min_close_panel.pkl")
        Path(f).write_bytes(b"not the frozen panel")
        sha = ip.verify_file(f, None)
        assert ip.verify_file(f, sha) == sha == ip.verify_file(f, sha[:12].upper())
        for bad, err in (("0" * 64, ip.InputPinError), ("frozen", ip.InputPinError),
                         (sha[:8], ValueError)):
            try:
                ip.verify_file(f, bad)
                raise AssertionError(f"{bad!r} 應該 {err.__name__}")
            except err:
                pass
        g = os.path.join(d, "unlisted.pkl")
        Path(g).write_bytes(b"x")
        try:
            ip.verify_file(g, "frozen")
            raise AssertionError("沒有登錄的檔名應該 KeyError")
        except KeyError:
            pass
    df = pd.DataFrame({"a": [3, 1, 2], "b": ["x", "y", "z"]})
    assert ip.frame_sha256(df, ["a"]) == ip.frame_sha256(df.iloc[::-1], ["a"])
    assert ip.frame_sha256(df, ["a"]) != ip.frame_sha256(df.assign(b="q"), ["a"])


def test_strong_move_cache_pin():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "panels.pkl")
        pd.to_pickle(("p", "ex"), f)
        assert sm.load_panels(cache=f, cache_sha256=ip.file_sha256(f)) == ("p", "ex")
        for cache, pin, err in ((f, "0" * 64, ip.InputPinError),
                                (os.path.join(d, "missing.pkl"), "0" * 64, FileNotFoundError)):
            try:
                sm.load_panels(cache=cache, cache_sha256=pin)
                raise AssertionError(f"應該 {err.__name__}")
            except err:
                pass


def test_load_daily_panels_content_pin():
    rows = pd.concat([raw_rows("2330.TW"), raw_rows("2317.TW", split_at=4)], ignore_index=True)
    with read_sql_stub(lambda params: rows.copy()):
        p = c.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE)
    sha = p.meta["content_sha256"]
    with read_sql_stub(lambda params: rows.iloc[::-1].reset_index(drop=True)):
        assert c.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE,
                                   expect_content_sha256=sha[:16]).meta["content_sha256"] == sha
    moved = rows.copy()
    moved.loc[3, "close"] = 101.0                         # 一列被 rebuild 改寫
    with read_sql_stub(lambda params: moved):
        try:
            c.load_daily_panels("2024-01-01", engine=SENTINEL_ENGINE,
                                expect_content_sha256=sha)
            raise AssertionError("內容變了應該 InputPinError")
        except ip.InputPinError:
            pass


def test_derive_min_close_panel():
    """合成長表 → derive：pivot 對；compare(new, new) 全等；pickled_sha256 對同物件穩定、對值變動敏感。"""
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2024-01-01", periods=5)
    long = pd.DataFrame([(day, s, *rng.uniform(10, 20, 2)) for day in d for s in ("1101", "2330")
                         if not (day == d[2] and s == "2330")],
                        columns=["d", "sym", "px_last", "px_first"])
    new = dmc.derive(long)
    assert set(new) == {"last", "first"} and new["last"].shape == (5, 2)
    assert np.isnan(new["last"].loc[d[2], "2330"])                    # 缺列 → NaN，不補值
    row = long[(long.d == d[0]) & (long.sym == "1101")].iloc[0]
    assert new["first"].loc[d[0], "1101"] == row.px_first
    rep = dmc.compare(new, new)
    assert all(v["frame_equal"] and v["same_grid"] and v["max_abs_diff"] == 0 for v in rep.values())
    assert dmc.pickled_sha256(new, 4) == dmc.pickled_sha256(dmc.derive(long), 4)
    moved = {k: v.copy() for k, v in new.items()}
    moved["last"].iloc[0, 0] += 1.0
    assert dmc.pickled_sha256(moved, 4) != dmc.pickled_sha256(new, 4)
    assert not dmc.compare(moved, new)["last"]["frame_equal"]


def test_derive_min_close_panel_refuses_datas_out():
    argv = sys.argv
    try:
        sys.argv = ["derive_min_close_panel.py", "--out", os.path.join(dmc.PROJECT_ROOT, "Datas", "x.pkl")]
        dmc.main()
        raise AssertionError("--out 指向 Datas/ 應該被拒")
    except SystemExit as e:
        assert e.code == 2
    finally:
        sys.argv = argv


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} passed")
