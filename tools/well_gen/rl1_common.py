"""rulelib_htf1 — shared layer: U9 4h OHLCV, calendar resample to 1D / 1W, rule library (S6 scanner cards + TSMOM / reversal / Bollinger),
position accounting and W1 daily basket (spec: autoresearch/rulelib_htf1/design.md). Zero RL / training / frozen read (dev < 2024-12-11)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.mcts_oracle.s6_ta_scanner import card_scan, wilder_atr                    # noqa: E402
from tools.well_gen.wf1_run import build_segments_full, MAKER, TAKER, sharpe        # noqa: E402,F401
from tools.universal_probe.tsmom_scan import UNIVERSE9                                # noqa: E402

OUTD = ROOT / "autoresearch" / "rulelib_htf1"; REP = OUTD / "reports"
DEV_END = pd.Timestamp("2024-12-11")
TFS = ["4h", "1D", "1W"]
PARAMS = {"trend_atr": 1.0, "sr_band": 0.25, "donch_scale": 1.0, "kz": 3.0, "dtb_tol": 0.25}


def load_4h(sym: str) -> pd.DataFrame:
    a = np.load(ROOT / "Datas" / "universal" / f"{sym}_4hour.npy")
    idx = pd.to_datetime(a[:, 0], unit="s")
    d = pd.DataFrame({"o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4], "v": a[:, 5]}, index=idx).sort_index()
    return d[d.index < DEV_END]


def resample(d4: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "4h":
        return d4
    rule = "1D" if tf == "1D" else "W-MON"
    r = d4.resample(rule, label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    return r


# ─────────────────────────── rule library ───────────────────────────
def rule_positions(bars: pd.DataFrame, fam: str, arm: str, param) -> np.ndarray:
    O, H, L, C = (bars[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    atr = wilder_atr(H, L, C)
    n = len(C); pos = np.zeros(n)
    if fam == "TREND" and arm == "zz":
        p = dict(PARAMS, kz=param); pos, _ = card_scan("zz", "kz3", O, H, L, C, atr, p)
    elif fam == "TREND" and arm in ("tsmom", "tsmom_long"):
        L_ = int(param); r = np.full(n, np.nan); r[L_:] = C[L_:] / C[:-L_] - 1.0
        pos = np.sign(np.nan_to_num(r)); pos[:L_] = 0
        if arm == "tsmom_long":
            pos = np.where(pos > 0, 1.0, 0.0)
    elif fam == "BREAKOUT" and arm == "donch":
        pos, _ = card_scan("donch", f"N{int(param)}", O, H, L, C, atr, PARAMS)
    elif fam == "BREAKOUT" and arm == "sr_breakout":
        pos, _ = card_scan("sr", "breakout", O, H, L, C, atr, PARAMS)
    elif fam == "BREAKOUT" and arm == "dtb":
        pos, _ = card_scan("dtb", "tol025", O, H, L, C, atr, PARAMS)
    elif fam == "REVERSAL" and arm == "sr_bounce":
        pos, _ = card_scan("sr", "bounce", O, H, L, C, atr, PARAMS)
    elif fam == "REVERSAL" and arm in ("hammer", "invham", "engulf", "star"):
        pos, _ = card_scan("kline", arm, O, H, L, C, atr, PARAMS)
    elif fam == "REVERSAL" and arm == "rev1":
        r1 = np.concatenate([[0.0], np.diff(np.log(C))]); pos = -np.sign(r1)
    elif fam == "REVERSAL" and arm == "boll":
        s = pd.Series(C); ma = s.rolling(20).mean(); sd = s.rolling(20).std(); z = ((s - ma) / sd).to_numpy()
        state = 0.0
        for i in range(n):
            zi = z[i]
            if not np.isfinite(zi):
                pos[i] = 0.0; continue
            if state == 0.0 and abs(zi) > 2.0:
                state = -np.sign(zi)
            elif state != 0.0 and abs(zi) < 0.5:
                state = 0.0
            pos[i] = state
    else:
        raise ValueError((fam, arm))
    pos = np.asarray(pos, float)
    pos[:60] = 0.0                                   # scanner warm-up convention (60 TF bars)
    return pos


ARMS = ([("TREND", "zz", k) for k in (2.4, 3.0, 3.6)] + [("TREND", "tsmom", L) for L in (5, 10, 20, 40)] + [("TREND", "tsmom_long", L) for L in (5, 10, 20, 40)]
        + [("BREAKOUT", "donch", N) for N in (20, 55)] + [("BREAKOUT", "sr_breakout", None), ("BREAKOUT", "dtb", None)]
        + [("REVERSAL", "sr_bounce", None)] + [("REVERSAL", k, None) for k in ("hammer", "invham", "engulf", "star")]
        + [("REVERSAL", "rev1", None), ("REVERSAL", "boll", None)])


def pnl(bars: pd.DataFrame, pos: np.ndarray, cost: float) -> pd.Series:
    """pos_t acts on r_{t+1} = C_{t+1}/C_t - 1; legs |Δpos| charged at cost. Returns per-bar net indexed by the bar it accrues on."""
    C = bars.c.to_numpy(float); r = np.concatenate([[0.0], C[1:] / C[:-1] - 1.0])
    p_lag = np.concatenate([[0.0], pos[:-1]])
    legs = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = p_lag * r - legs * cost
    return pd.Series(net, index=bars.index)


def w1_daily() -> pd.Series:
    d = build_segments_full(); d = d[d.ts + pd.Timedelta(hours=24) <= DEV_END].sort_values(["sym", "ts"])
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    net = d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER
    return pd.Series(net.to_numpy(), index=d.ts.dt.floor("D").to_numpy()).groupby(level=0).mean().sort_index()
