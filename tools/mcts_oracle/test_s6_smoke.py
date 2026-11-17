#!/usr/bin/env python
"""Stage 6 smoke tests（spec §6；執行 G0'/G1' 前必過）。

1. 截斷不變性（防重繪，L-S3-01）：五卡 base 訊號於全序列 vs 截斷序列
   逐位一致（_mfx 變體為未來定義出場，spec 已揭露，豁免此測試）。
2. Track B 形狀濾波合成案例：單調段保留、段內反轉段遮罩、
   mfe 平坦區違反遮罩；n(1−2κ)>1 淨正性質。
3. 資料對齊：OHLC join 覆蓋、s5_labels ts 對齊（real data、F1/valid 抽測）。

1、3 需要本機資料（oracle 訊號 parquet、`Datas/` 鏡像），不隨 repo 發佈；
缺檔時 pytest.skip 並列出缺的路徑，2 為合成資料、永遠會跑。

執行（repo root）：
  uv run python tools/mcts_oracle/test_s6_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import COST_RT  # noqa: E402
from tools.mcts_oracle import s6_ta_scanner as sc  # noqa: E402
from tools.mcts_oracle.s6_shape_labels import shape_filter  # noqa: E402

PASS = 0

UNIVERSE_FILES = tuple(SIGNALS_DIR / f"BTCUSDT_1min_D60_{s}.parquet"
                       for s in ("train", "valid"))
S5_LABELS = REPO_ROOT / "Datas" / "s5_labels_F1_valid_d1.parquet"


def need(*paths: Path) -> None:
    """缺資料檔就 skip，並寫出缺的是哪些（repo 不附這些資料）。"""
    missing = [str(p.relative_to(REPO_ROOT)) for p in paths if not p.exists()]
    if missing:
        pytest.skip("需要本機研究資料（不隨 repo 發佈）：" + ", ".join(missing))


def ok(name: str, cond: bool):
    global PASS
    assert cond, f"SMOKE FAIL: {name}"
    PASS += 1
    print(f"  ok {PASS}: {name}")


# ── 1. 截斷不變性（15min TF、real data F1/valid 前 40k bars）────────────────

def test_truncation():
    need(*UNIVERSE_FILES, sc.RAW_NPY)
    ts, r = load_universe_ts("F1", SIGNALS_DIR, "valid")
    n = min(40_000, len(ts))
    ts = ts[:n]
    o, h, l, c = sc.load_ohlc_aligned(ts, np.full(n, np.nan))
    O, H, L, C, cidx = sc.tf_resample(ts, o, h, l, c, 15)
    atr = sc.wilder_atr(H, L, C)
    n_tf = len(C)
    cuts = [int(n_tf * f) for f in (0.5, 0.75, 0.9)]
    for card, variant in sc.RULES:
        pos_full, _ = sc.card_scan(card, variant, O, H, L, C, atr,
                                   sc.BASE_PARAMS)
        for cut in cuts:
            atr_c = sc.wilder_atr(H[:cut], L[:cut], C[:cut])
            pos_cut, _ = sc.card_scan(card, variant, O[:cut], H[:cut],
                                      L[:cut], C[:cut], atr_c, sc.BASE_PARAMS)
            ok(f"truncation {card}_{variant}@15min cut={cut}",
               bool((pos_full[:cut] == pos_cut).all()))


# ── 2. Track B 形狀濾波合成案例 ──────────────────────────────────────────────

def test_shape_filter():
    n_mult, kappa = 3, 0.15
    B = n_mult * COST_RT                     # 42 bps
    kb = kappa * B
    # 段 A（單調緩升，逆行 < κB）→ 保留；段 B（先升後全回吐再衝線）→ 遮罩
    stepsA = np.full(20, B / 18)             # 平滑上行，總 gross > B
    stepsB = np.concatenate([np.full(10, B / 8), np.full(8, -B / 8),
                             np.full(12, B / 6)])  # 段內 drawdown = B > κB
    r = np.concatenate([stepsA, [0.0] * 5, stepsB, [0.0] * 5])
    t = np.zeros(len(r), dtype=np.int8)
    t[:20] = 1
    t[25:55] = 1
    S = np.concatenate([[0.0], np.cumsum(r)])
    out, st = shape_filter(t, S, B, kappa, None)
    ok("shape he: 單調段保留", bool((out[:20] == 1).all()))
    ok("shape he: 反轉段遮罩", bool((out[25:55] == 2).all()))
    ok("shape he: 統計 kept=1 idd-mask=1",
       st["n_kept"] == 1 and st["n_mask_idd"] == 1)
    # 保留段淨正性質：gross ≥ B ⇒ net ≥ (n(1−2κ)−1)·c_rt > 0（jitter κ 邊界）
    grossA = float(S[20] - S[0])
    ok("shape he: n(1−2κ)>1 淨正保證",
       grossA - 2 * kb - COST_RT > 0)

    # mfe 平坦區：段 C 出場點後立即大幅反走 > κB → flat-mask
    stepsC = np.full(20, B / 18)
    after = np.full(3, -2 * kb)              # 出場後 3 bar 內急跌
    r2 = np.concatenate([stepsC, after, [0.0] * 5])
    t2 = np.zeros(len(r2), dtype=np.int8)
    t2[:20] = 1
    S2 = np.concatenate([[0.0], np.cumsum(r2)])
    out2, st2 = shape_filter(t2, S2, B, kappa, 5)
    ok("shape mfe: 平坦區違反遮罩",
       bool((out2[:20] == 2).all()) and st2["n_mask_flat"] == 1)
    # 平坦版（出場後走平）→ 保留
    r3 = np.concatenate([stepsC, np.zeros(8)])
    t3 = np.zeros(len(r3), dtype=np.int8)
    t3[:20] = 1
    S3 = np.concatenate([[0.0], np.cumsum(r3)])
    out3, st3 = shape_filter(t3, S3, B, kappa, 5)
    # 段尾最後 m bar 上行斜率 = B/18 × 5 ≈ 0.28B > κB? 0.278B > 0.15B → 會被
    # pre-extremum 平坦違反遮罩——改用尾端趨平的路徑驗證保留分支
    r4 = np.concatenate([np.full(15, B / 13), np.full(5, kb / 10),
                         np.zeros(8)])
    t4 = np.zeros(len(r4), dtype=np.int8)
    t4[:20] = 1
    S4 = np.concatenate([[0.0], np.cumsum(r4)])
    out4, st4 = shape_filter(t4, S4, B, kappa, 5)
    ok("shape mfe: 前後平坦段保留",
       bool((out4[:20] == 1).all()) and st4["n_kept"] == 1)


# ── 3. 對齊（real data 抽測）────────────────────────────────────────────────

def test_alignment():
    need(*UNIVERSE_FILES, sc.RAW_NPY, S5_LABELS)
    ts, r = load_universe_ts("F1", SIGNALS_DIR, "valid")
    o, h, l, c = sc.load_ohlc_aligned(ts, np.full(len(ts), np.nan))
    ok("OHLC join coverage ≥0.999（assert 內建）", True)
    ok("OHLC 完整性 H≥max(O,C), L≤min(O,C)",
       bool((h >= np.maximum(o, c) - 1e-9).all()
            and (l <= np.minimum(o, c) + 1e-9).all()))
    base = pd.read_parquet(S5_LABELS)
    ok("s5_labels F1/valid d1 讀取", len(base) == len(ts))
    # expand_to_1min 語義：TF bar k 收盤 → 次 1min bar 生效
    pos_tf = np.array([0, 1, 1, 0, -1], dtype=np.int8)
    cidx = np.array([1, 3, 5, 7, 9])
    t = sc.expand_to_1min(pos_tf, cidx, 12)
    exp = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, -1, -1], dtype=np.int8)
    ok("expand_to_1min 次 bar 語義", bool((t == exp).all()))


def _run_script_step(label: str, fn) -> bool:
    """跑一個步驟；缺資料被 skip 時回 True（腳本模式結尾據此如實回報）。"""
    print(label)
    try:
        fn()
    except pytest.skip.Exception as e:
        print(f"  skip: {e}")
        return True
    return False


def _summary(n_pass: int, n_skipped: int) -> str:
    if n_skipped:
        return f"SMOKE PASS ({n_pass} checks, {n_skipped} steps skipped)"
    return f"SMOKE ALL PASS ({n_pass} checks)"


if __name__ == "__main__":
    skipped = [
        _run_script_step("[1/3] 截斷不變性（禁重繪）", test_truncation),
        _run_script_step("[2/3] Track B 形狀濾波", test_shape_filter),
        _run_script_step("[3/3] 對齊", test_alignment),
    ]
    print("\n" + _summary(PASS, sum(skipped)))
