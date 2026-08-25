#!/usr/bin/env python
"""Stage 6 §2-A/§3 — Track A 五卡 TA 掃描器＋事件頻率普查。

spec：autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6_ta_demo.md（預註冊）。

五卡：kline_ev（4 幾何族，方向由前置趨勢語義決定）/ sr（bounce+breakout）/
donch（N∈{20,55}）/ zz（k_z=3）/ dtb（zigzag pivot 基底）。

共通約定（spec 附錄 A）：
  - 訊號生成於價格空間（raw OHLC 對齊宇宙 ts）；會計 = 宇宙 gap-zeroed r。
  - TF bar = calendar floor 重採樣（bar 收盤 = 區內最後 1min close）。
  - 執行 = 次 1min bar 收盤成交（保守一根延遲）：TF bar k 收盤於 1min index
    c_k 確認 → target[c_k+1 : c_{k+1}+1] = pos_tf[k]。
  - ATR = TF 上 Wilder ATR(20)（ewm alpha=1/20，因果、截斷不變）。
  - slice 頭 warmup 60 TF bars 不出訊號；反向訊號 = 直接翻倉。
  - 禁重繪：pivot 只於確認後使用；全卡通過截斷不變性 smoke。

模式：
  --census   pooled dev 宇宙（ts < 2022-01-01）全卡×TF 頻率普查
             → reports/stage6_census.tsv
  --targets  依 --arms-json 名單逐 (fold×split) 物化 1min target
             → Datas/s6_ta_targets_{fold}_{split}[{_plo|_phi}].parquet
             （--perturb lo|hi 時主參數 ×0.8/×1.2 重生成，K3' 用）

執行（repo root）：
  uv run python tools/mcts_oracle/s6_ta_scanner.py --census
  uv run python tools/mcts_oracle/s6_ta_scanner.py --targets --arms-json <path>
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402

COST_RT = 2.0 * COST_PER_SIDE_TAKER
B_REF = 3.0 * COST_RT            # _mfx 平坦區參考障礙（spec §2-A）
MFX_KAPPA = 0.15
MFX_M = 5                        # 1min bars
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
REPORTS = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
TF_MIN = {"1min": 1, "5min": 5, "15min": 15, "1h": 60, "4h": 240}
WARMUP_TF = 60
ATR_PERIOD = 20
DEV_END = np.datetime64("2022-01-01")
FOLDS = ("F1", "F2", "F3", "F4")
SPLITS = ("train", "valid")

# 主參數（K3' ±20% 擾動軸；spec 附錄 A）
BASE_PARAMS = dict(trend_atr=1.0, sr_band=0.25, donch_scale=1.0,
                   kz=3.0, dtb_tol=0.25)
PERTURB = {"lo": 0.8, "hi": 1.2}


# ── 資料載入 ─────────────────────────────────────────────────────────────────

def load_dev_universe():
    """pooled dev 宇宙（普查用；ts < 2022-01-01 硬性 clamp）。"""
    frames = [pd.read_parquet(SIGNALS_DIR / f"BTCUSDT_1min_D60_{s}.parquet",
                              columns=["ts", "close", "best_target_flat"])
              for s in ("train", "valid")]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    m = (df["best_target_flat"].to_numpy() >= 0) & \
        (df["ts"].to_numpy() < DEV_END)
    u = df[m].reset_index(drop=True)
    close = u["close"].to_numpy(np.float64)
    r = np.empty(len(u))
    r[:-1] = close[1:] / close[:-1] - 1.0
    r[-1] = 0.0
    ts = pd.to_datetime(u["ts"])
    gap = ts.diff().dt.total_seconds().to_numpy()
    r[np.flatnonzero(gap[1:] > 60.0)] = 0.0
    return ts.to_numpy(), r, close


_OHLC_CACHE = None


def load_ohlc_aligned(ts: np.ndarray, close_universe: np.ndarray):
    """raw npy OHLC 以 ts inner-join 對齊宇宙（覆蓋 assert ≥0.999；
    缺列以宇宙 close 填平 bar——保守，不產生假影線）。"""
    global _OHLC_CACHE
    if _OHLC_CACHE is None:
        arr = np.load(RAW_NPY, allow_pickle=True)
        raw_ts = pd.DatetimeIndex(arr[:, 0]).values.astype("datetime64[ns]")
        _OHLC_CACHE = (raw_ts, arr[:, 1:5].astype(np.float64))
    raw_ts, ohlc = _OHLC_CACHE
    ts = ts.astype("datetime64[ns]")
    idx = np.searchsorted(raw_ts, ts)
    idx_c = np.clip(idx, 0, len(raw_ts) - 1)
    hit = raw_ts[idx_c] == ts
    cov = float(hit.mean())
    assert cov >= 0.999, f"OHLC join coverage {cov:.4f} < 0.999"
    out = ohlc[idx_c].copy()
    if (~hit).any():
        fill = np.asarray(close_universe, dtype=np.float64).copy()
        if np.isnan(fill).any():                # 呼叫端無宇宙 close → 鄰近 ffill
            jc = out[:, 3].copy()
            jc[~hit] = np.nan
            jc = pd.Series(jc).ffill().bfill().to_numpy()
            fill = np.where(np.isnan(fill), jc, fill)
        out[~hit] = fill[~hit, None]
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


def tf_resample(ts: np.ndarray, o, h, l, c, tf_min: int):
    """calendar-floor TF bins；回傳 (O,H,L,C)_tf 與每 TF bar 最後 1min index。"""
    if tf_min == 1:
        return o, h, l, c, np.arange(len(ts))
    binid = ts.astype("datetime64[m]").astype(np.int64) // tf_min
    change = np.flatnonzero(np.diff(binid)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(ts)]])
    O = o[starts]
    C = c[ends - 1]
    H = np.maximum.reduceat(h, starts)
    L = np.minimum.reduceat(l, starts)
    return O, H, L, C, ends - 1


def wilder_atr(H, L, C, period: int = ATR_PERIOD):
    """Wilder ATR = TR 的 ewm(alpha=1/period)（因果、截斷不變）；前 period 根 NaN。"""
    prev_c = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - prev_c), np.abs(L - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    atr[:period] = np.nan
    return atr


# ── 卡 1：K 線事件（4 幾何族；方向由前置趨勢語義決定）─────────────────────────

def _kline_geometry(O, H, L, C):
    """回傳幾何布林（沿 modules/feedback/kline.py 幾何逐字移植、向量化）。"""
    body = np.abs(C - O)
    rng = H - L
    lo_sh = np.minimum(O, C) - L
    up_sh = H - np.maximum(O, C)
    hammer = (body < 0.2 * rng) & (lo_sh >= 2 * body) & (up_sh < body)
    invham = (body < 0.2 * rng) & (up_sh >= 2 * body) & (lo_sh < body)

    Op, Hp, Lp, Cp = (np.roll(x, 1) for x in (O, H, L, C))
    eng_bull = (Cp < Op) & (C > O) & (O < Cp) & (C > Op)
    eng_bear = (Cp > Op) & (C < O) & (O > Cp) & (C < Op)
    eng_bull[0] = eng_bear[0] = False

    O1, H1, L1, C1 = (np.roll(x, 2) for x in (O, H, L, C))
    O2, H2, L2, C2 = Op, Hp, Lp, Cp
    b1, r1 = np.abs(C1 - O1), H1 - L1
    b2, r2 = np.abs(C2 - O2), H2 - L2
    b3, r3 = body, rng
    morning = ((C1 < O1) & (b1 > 0.6 * r1) & (b2 < 0.3 * r2)
               & (O2 < C1) & (C2 < C1)
               & (C > O) & (b3 > 0.6 * r3) & (C > (O1 + C1) / 2))
    evening = ((C1 > O1) & (b1 > 0.6 * r1) & (b2 < 0.3 * r2)
               & (O2 > C1) & (C2 > C1)
               & (C < O) & (b3 > 0.6 * r3) & (C < (O1 + C1) / 2))
    morning[:2] = evening[:2] = False
    return dict(hammer=hammer, invham=invham,
                eng_bull=eng_bull, eng_bear=eng_bear,
                morning=morning, evening=evening)


def kline_event_dirs(O, H, L, C, atr, trend_atr: float):
    """回傳 4 族的 per-TF-bar 事件方向陣列 {family: int8 evd}。"""
    g = _kline_geometry(O, H, L, C)
    dc = C - np.concatenate([np.full(ATR_PERIOD, np.nan), C[:-ATR_PERIOD]])
    thr = trend_atr * atr
    up_tr = dc >= thr
    dn_tr = dc <= -thr
    z = np.zeros(len(C), dtype=np.int8)
    fams = {}
    for fam, bull_geo, bear_geo in (
            ("hammer", g["hammer"] & dn_tr, g["hammer"] & up_tr),
            ("invham", g["invham"] & dn_tr, g["invham"] & up_tr),
            ("engulf", g["eng_bull"] & dn_tr, g["eng_bear"] & up_tr),
            ("star", g["morning"] & dn_tr, g["evening"] & up_tr)):
        evd = z.copy()
        evd[bull_geo] = 1
        evd[bear_geo] = -1
        fams[fam] = evd
    return fams


def pos_from_events(evd: np.ndarray, exit_bars: int, warm: int = WARMUP_TF):
    """事件驅動狀態機：事件→進場/翻倉（同向刷新時限）；exit_bars 無新事件→平倉。"""
    n = len(evd)
    pos = np.zeros(n, dtype=np.int8)
    entries = []
    p, entry = 0, -1
    for k in range(warm, n):
        d = evd[k]
        if d != 0:
            if d != p:
                entries.append((k, int(d)))
            p, entry = int(d), k
        elif p != 0 and k - entry >= exit_bars:
            p = 0
        pos[k] = p
    return pos, entries


# ── 卡 2：支撐壓力（fractal p5、聚類 band×ATR、雙模式）──────────────────────

class _Levels:
    """已確認 pivot 的 rolling 水平聚類（sorted lists；≥2 touches 才 active）。
    prune：距現價 >20×ATR 剔除、上限 50 條最近——純因果，截斷不變。"""

    MAXN = 50

    def __init__(self):
        self.px: list[float] = []
        self.cnt: list[int] = []

    def add(self, p: float, tol: float):
        i = bisect.bisect_left(self.px, p)
        best, bd = -1, tol
        for j in (i - 1, i):
            if 0 <= j < len(self.px) and abs(self.px[j] - p) <= bd:
                best, bd = j, abs(self.px[j] - p)
        if best >= 0:
            c = self.cnt[best]
            newp = (self.px[best] * c + p) / (c + 1)
            del self.px[best], self.cnt[best]
            i2 = bisect.bisect_left(self.px, newp)
            self.px.insert(i2, newp)
            self.cnt.insert(i2, c + 1)
        else:
            self.px.insert(i, p)
            self.cnt.insert(i, 1)

    def prune(self, ref: float, dist: float):
        keep = [(p, c) for p, c in zip(self.px, self.cnt) if abs(p - ref) <= dist]
        if len(keep) > self.MAXN:
            keep.sort(key=lambda t: abs(t[0] - ref))
            keep = keep[:self.MAXN]
            keep.sort()
        self.px = [p for p, _ in keep]
        self.cnt = [c for _, c in keep]

    def nearest(self, ref: float):
        """回傳 (support, resistance)：active（cnt≥2）中最近的下方/上方水平。"""
        sup = res = None
        i = bisect.bisect_right(self.px, ref)
        for j in range(i - 1, -1, -1):
            if self.cnt[j] >= 2:
                sup = self.px[j]
                break
        for j in range(i, len(self.px)):
            if self.cnt[j] >= 2:
                res = self.px[j]
                break
        return sup, res


def scan_sr(O, H, L, C, atr, mode: str, band: float, exit_bars: int = 20,
            warm: int = WARMUP_TF):
    """雙模式支撐壓力。bounce：觸帶收回 → fade；breakout：收盤穿帶 → 順向。"""
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    entries = []
    lv = _Levels()
    p, entry = 0, -1
    for k in range(n):
        a = atr[k]
        fin = np.isfinite(a)
        if k >= 4 and fin:
            j = k - 2                       # fractal p5：確認延遲 2 bars
            if H[j] == H[j - 2:j + 3].max():
                lv.add(float(H[j]), band * a)
            if L[j] == L[j - 2:j + 3].min():
                lv.add(float(L[j]), band * a)
            if k % 20 == 0:
                lv.prune(float(C[k]), 20.0 * a)
        sig = 0
        if fin and k >= warm:
            w = band * a
            if mode == "bounce":
                sup, res = lv.nearest(float(C[k]))
                if sup is not None and L[k] <= sup + w and C[k] > sup:
                    sig = 1
                elif res is not None and H[k] >= res - w and C[k] < res:
                    sig = -1
            else:
                # breakout：以前一根收盤定參考水平（由上而下/由下而上穿帶；
                # sup_p ≤ C[k-1] 保證「自上方穿越」）
                sup_p, res_p = lv.nearest(float(C[k - 1]))
                if sup_p is not None and C[k] < sup_p - w:
                    sig = -1
                elif res_p is not None and C[k] > res_p + w:
                    sig = 1
        if sig != 0:
            if sig != p:
                entries.append((k, sig))
            p, entry = sig, k               # 同向訊號刷新時限
        elif p != 0 and k - entry >= exit_bars:
            p = 0
        pos[k] = p
    return pos, entries


# ── 卡 3：Donchian 通道（N∈{20,55}；對向 N/2 半通道出場）────────────────────

def scan_donch(H, L, C, N: int, warm: int = WARMUP_TF):
    hh = pd.Series(H).shift(1).rolling(N).max().to_numpy()
    ll = pd.Series(L).shift(1).rolling(N).min().to_numpy()
    N2 = N // 2
    hh2 = pd.Series(H).shift(1).rolling(N2).max().to_numpy()
    ll2 = pd.Series(L).shift(1).rolling(N2).min().to_numpy()
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    entries = []
    p = 0
    for k in range(max(warm, N + 1), n):
        if C[k] > hh[k]:
            if p != 1:
                entries.append((k, 1))
            p = 1
        elif C[k] < ll[k]:
            if p != -1:
                entries.append((k, -1))
            p = -1
        elif p == 1 and C[k] < ll2[k]:
            p = 0
        elif p == -1 and C[k] > hh2[k]:
            p = 0
        pos[k] = p
    return pos, entries


# ── 卡 4：zigzag 趨勢跟隨（k_z×ATR 反轉確認；always-in）─────────────────────

def scan_zz(C, atr, kz: float, warm: int = WARMUP_TF, collect_pivots: bool = False):
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    entries = []
    pivots = []                      # (bar_idx_of_extreme, price, sign) 確認序
    dirn = 0
    hi, hi_i = -np.inf, -1
    lo, lo_i = np.inf, -1
    p = 0
    for k in range(n):
        a = atr[k]
        if not np.isfinite(a):
            pos[k] = p
            continue
        c = C[k]
        if c > hi:
            hi, hi_i = c, k
        if c < lo:
            lo, lo_i = c, k
        thr = kz * a
        if dirn >= 0 and hi - c >= thr:      # 高點反轉確認 → 空
            pivots.append((hi_i, hi, 1))
            dirn = -1
            lo, lo_i = c, k
            if k >= warm:
                if p != -1:
                    entries.append((k, -1))
                p = -1
        elif dirn <= 0 and c - lo >= thr:    # 低點反轉確認 → 多
            pivots.append((lo_i, lo, -1))
            dirn = 1
            hi, hi_i = c, k
            if k >= warm:
                if p != 1:
                    entries.append((k, 1))
                p = 1
        pos[k] = p
    if collect_pivots:
        return pos, entries, pivots
    return pos, entries


# ── 卡 5：雙頂底（zigzag pivot 基底、neckline 突破、measured move）──────────

def scan_dtb(C, atr, kz: float, tol: float, exit_bars: int = 40,
             warm: int = WARMUP_TF):
    """雙頂/雙底：相鄰同向 swing 極值價差 ≤ tol×ATR、頸線突破進場、
    measured move 達標 ∨ 時間出場 ∨ 反向訊號翻倉；
    型態失效 = 新確認 pivot 超越型態極值 tol×ATR。"""
    n = len(C)
    pos = np.zeros(n, dtype=np.int8)
    entries = []
    dirn = 0
    hi, hi_i = -np.inf, -1
    lo, lo_i = np.inf, -1
    piv = []                                  # (price, sign) 確認序
    armed = None                              # (sign, neckline, height, invalid)
    p, entry, target = 0, -1, np.nan
    for k in range(n):
        a = atr[k]
        if not np.isfinite(a):
            pos[k] = p
            continue
        c = C[k]
        if c > hi:
            hi, hi_i = c, k
        if c < lo:
            lo, lo_i = c, k
        thr = kz * a
        new_piv = None
        if dirn >= 0 and hi - c >= thr:
            new_piv = (hi, 1)
            dirn = -1
            lo, lo_i = c, k
        elif dirn <= 0 and c - lo >= thr:
            new_piv = (lo, -1)
            dirn = 1
            hi, hi_i = c, k
        if new_piv is not None:
            piv.append(new_piv)
            if armed is not None and (
                    (armed[0] < 0 and new_piv[1] == 1
                     and new_piv[0] > armed[3])
                    or (armed[0] > 0 and new_piv[1] == -1
                        and new_piv[0] < armed[3])):
                armed = None                  # 失效：新 pivot 超越型態極值
            if len(piv) >= 3 and piv[-1][1] == piv[-3][1]:
                p1, s1 = piv[-3]
                p2, s2 = piv[-1]
                neck = piv[-2][0]
                if abs(p1 - p2) <= tol * a:
                    if s1 == 1:               # 雙頂 → 短
                        top = max(p1, p2)
                        armed = (-1, neck, top - neck, top + tol * a)
                    else:                     # 雙底 → 多
                        bot = min(p1, p2)
                        armed = (1, neck, neck - bot, bot - tol * a)
        sig = 0
        if armed is not None and k >= warm:
            s, neck, hgt, _ = armed
            if s < 0 and c < neck:
                sig, target = -1, neck - hgt
                armed = None
            elif s > 0 and c > neck:
                sig, target = 1, neck + hgt
                armed = None
        if sig != 0:
            if sig != p:
                entries.append((k, sig))
            p, entry = sig, k
        elif p != 0:
            if (p > 0 and c >= target) or (p < 0 and c <= target) \
                    or k - entry >= exit_bars:
                p = 0
        pos[k] = p
    return pos, entries


# ── 掃描調度 ─────────────────────────────────────────────────────────────────

def card_scan(card: str, variant: str, O, H, L, C, atr, params: dict):
    """回傳 (pos_tf int8, entries [(tf_idx, dir)])。"""
    if card == "kline":
        evd = kline_event_dirs(O, H, L, C, atr, params["trend_atr"])[variant]
        return pos_from_events(evd, exit_bars=20)
    if card == "sr":
        return scan_sr(O, H, L, C, atr, variant, band=params["sr_band"])
    if card == "donch":
        N = int(round(int(variant[1:]) * params["donch_scale"]))
        return scan_donch(H, L, C, N)
    if card == "zz":
        return scan_zz(C, atr, kz=params["kz"])
    if card == "dtb":
        return scan_dtb(C, atr, kz=BASE_PARAMS["kz"], tol=params["dtb_tol"])
    raise ValueError(card)


# (card, variant) 全集；_mfx 變體僅 kline 與 donch 兩族（spec §2-A）
RULES = ([("kline", f) for f in ("hammer", "invham", "engulf", "star")]
         + [("sr", m) for m in ("bounce", "breakout")]
         + [("donch", n) for n in ("N20", "N55")]
         + [("zz", "kz3"), ("dtb", "tol025")])
MFX_FAMILIES = {"kline", "donch"}


def expand_to_1min(pos_tf: np.ndarray, close_idx: np.ndarray, n_1min: int):
    """pos_tf[k] → target[c_k+1 : c_{k+1}+1]（次 1min bar 收盤成交）。"""
    starts = close_idx + 1
    lengths = np.diff(np.concatenate([starts, [n_1min]]))
    t = np.zeros(n_1min, dtype=np.int8)
    if len(starts) and starts[0] < n_1min:
        t[starts[0]:] = np.repeat(pos_tf, lengths)[: n_1min - starts[0]]
    return t


def mfx_targets(entries, close_idx, S, n_1min: int, w_exit_tf: int, tf_min: int):
    """_mfx 變體：進場同 base，出場 = 進場後 W_exit 窗內 mfe 平坦區
    （κ=0.15、m=5、|ΔD| ≤ κ·B_REF；平坦區內取最佳 v·D bar；無滿足 → 窗末）。
    出場為未來定義（future_exit=true，僅教材用）。下一進場先到 → 翻倉。"""
    t = np.zeros(n_1min, dtype=np.int8)
    W = w_exit_tf * tf_min
    exec_idx = [min(close_idx[k] + 1, n_1min - 1) for k, _ in entries]
    for i, ((k, d), e0) in enumerate(zip(entries, exec_idx)):
        e_max = min(e0 + W, n_1min)
        nxt = exec_idx[i + 1] if i + 1 < len(entries) else n_1min
        e_max = min(e_max, nxt)
        if e0 >= e_max:
            continue
        seg = d * (S[e0 + 1:e_max + 1] - S[e0])       # v·D_u, u=e0+1..e_max
        m = MFX_M
        padded = np.concatenate([np.repeat(seg[:1], m), seg,
                                 np.repeat(seg[-1:], m)])
        sw = np.lib.stride_tricks.sliding_window_view(padded, 2 * m + 1)
        kb = MFX_KAPPA * B_REF
        ok = (sw.max(axis=1) - seg <= kb) & (seg - sw.min(axis=1) <= kb)
        cand = np.flatnonzero(ok)
        best_u = e_max if len(cand) == 0 else \
            e0 + 1 + int(cand[np.argmax(seg[cand])])
        t[e0:best_u] = d
    return t


# ── 普查 ────────────────────────────────────────────────────────────────────

def census():
    ts, r, close = load_dev_universe()
    o, h, l, c = load_ohlc_aligned(ts, close)
    n_days = len(ts) / 1440.0
    rows = []
    for tf_name, tf_min in TF_MIN.items():
        O, H, L, C, cidx = tf_resample(ts, o, h, l, c, tf_min)
        atr = wilder_atr(H, L, C)
        for card, variant in RULES:
            t0 = time.time()
            pos, entries = card_scan(card, variant, O, H, L, C, atr,
                                     BASE_PARAMS)
            per_day = len(entries) / n_days
            # 事件後 MFE/MAE（次 20 TF bars，ATR 單位，方向化；descriptive）
            mfe, mae = [], []
            for k, d in entries:
                a = atr[k]
                if not np.isfinite(a) or k + 1 >= len(C):
                    continue
                e = min(k + 21, len(C))
                if d > 0:
                    mfe.append((H[k + 1:e].max() - C[k]) / a)
                    mae.append((C[k] - L[k + 1:e].min()) / a)
                else:
                    mfe.append((C[k] - L[k + 1:e].min()) / a)
                    mae.append((H[k + 1:e].max() - C[k]) / a)
            q = (lambda x, p: round(float(np.percentile(x, p)), 3)
                 if x else float("nan"))
            rows.append(dict(
                card=card, variant=variant, tf=tf_name,
                n_events=len(entries), per_day=round(per_day, 3),
                in_band=bool(0.3 <= per_day <= 10.0),
                cover=round(float((pos != 0).mean()), 4),
                mfe_p50=q(mfe, 50), mfe_p90=q(mfe, 90),
                mae_p50=q(mae, 50), mae_p90=q(mae, 90),
                secs=round(time.time() - t0, 1)))
            print(f"  {card}_{variant}@{tf_name}: {per_day:.3f}/day "
                  f"({len(entries)} ev, {rows[-1]['secs']}s)", flush=True)
    df = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / "stage6_census.tsv", sep="\t", index=False)

    # 成臂名單（凍結判準：in_band；>24 → 每 (card,variant) 取最近 2/day 的 TF）
    # 1min 僅 documentation 不成臂（spec §2-A 凍結）
    band = df[df["in_band"] & (df["tf"] != "1min")].copy()
    base_arms = [dict(card=row["card"], variant=row["variant"], tf=row["tf"],
                      per_day=row["per_day"])
                 for _, row in band.iterrows()]
    n_mfx = sum(1 for a in base_arms if a["card"] in MFX_FAMILIES)
    if len(base_arms) + n_mfx > 24:
        picked = []
        for (card, variant), g in band.groupby(["card", "variant"]):
            g = g.assign(dist=(g["per_day"] - 2.0).abs())
            row = g.sort_values("dist").iloc[0]
            picked.append(dict(card=card, variant=variant, tf=row["tf"],
                               per_day=row["per_day"]))
        base_arms = picked
    out = []
    for a in base_arms:
        name = f"A_{a['card']}_{a['variant']}_{a['tf']}"
        out.append(dict(arm=name, **a, mfx=False))
        if a["card"] in MFX_FAMILIES:
            out.append(dict(arm=name + "_mfx", **a, mfx=True))
    path = REPORTS / "stage6_arms.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\ncensus done: {len(df)} rows, arms={len(out)} "
          f"(base {len(base_arms)}) → {path.name}")


# ── 物化（fold×split targets）────────────────────────────────────────────────

def build_targets(arms: list[dict], perturb: str | None):
    scale = PERTURB.get(perturb, 1.0)
    params = {k: v * scale for k, v in BASE_PARAMS.items()}
    suffix = f"_p{perturb}" if perturb else ""
    for fold in FOLDS:
        for split in SPLITS:
            ts, r = load_universe_ts(fold, SIGNALS_DIR, split)
            # OHLC：宇宙 close 從 r 反推不可行 → 直接由 raw join；宇宙 close 用
            # raw 的 close（join 覆蓋 assert 保證一致）
            o, h, l, c = load_ohlc_aligned(ts, np.full(len(ts), np.nan))
            S = np.concatenate([[0.0], np.cumsum(r)])
            cols = {}
            for tf_name in sorted({a["tf"] for a in arms},
                                  key=lambda x: TF_MIN[x]):
                O, H, L, C, cidx = tf_resample(ts, o, h, l, c, TF_MIN[tf_name])
                atr = wilder_atr(H, L, C)
                for a in [x for x in arms if x["tf"] == tf_name]:
                    pos, entries = card_scan(a["card"], a["variant"],
                                             O, H, L, C, atr, params)
                    if a["mfx"]:
                        w_exit = (int(round(int(a["variant"][1:])
                                            * params["donch_scale"]))
                                  if a["card"] == "donch" else 20)
                        cols[a["arm"]] = mfx_targets(
                            entries, cidx, S, len(ts), w_exit,
                            TF_MIN[tf_name])
                    else:
                        cols[a["arm"]] = expand_to_1min(pos, cidx, len(ts))
            df = pd.DataFrame({"ts": ts, **cols})
            path = (REPO_ROOT / "Datas"
                    / f"s6_ta_targets_{fold}_{split}{suffix}.parquet")
            df.to_parquet(path, index=False)
            cov = {k: float((v != 0).mean()) for k, v in cols.items()}
            print(f"  {fold}/{split}{suffix}: {len(df)} bars × {len(cols)} arms,"
                  f" cover {min(cov.values()):.4f}~{max(cov.values()):.4f}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", action="store_true")
    ap.add_argument("--targets", action="store_true")
    ap.add_argument("--arms-json", default=str(REPORTS / "stage6_arms.json"))
    ap.add_argument("--perturb", choices=["lo", "hi"], default=None)
    args = ap.parse_args()
    if args.census:
        census()
    if args.targets:
        arms = json.loads(Path(args.arms_json).read_text())
        build_targets(arms, args.perturb)


if __name__ == "__main__":
    main()
