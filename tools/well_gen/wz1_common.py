"""well_cap1 — shared layer for the capacity / liquidity sizing well
(spec: autoresearch/well_cap1/PROMPT_well_cap1.md).

Naming: `wc1` is taken by well_clock1, so this well uses the **wz1** tool prefix and the
**wc1x** report/TSV prefix (_common.md numbering-collision discipline).

Dev-only. Track S never trains: W1 segments with ts + 24h <= 2024-12-11, the 4h dollar-volume
panel is cut at SEG_DEV_END on load (the raw npy runs to 2026-06-11, past the frozen boundary
— cutting it is the FIRST thing every loader here does), and the bookDepth panel is the
ws1 one (2023-01-01 .. 2024-12-11).

  * W1 segments  : ws1_common.load_segments (wg7_common.load_w1_segments -> wf1_run)
  * liquidity    : DV = Volume x Close on Datas/universal/{SYM}_4hour.npy (col 5 = base-ccy
                   volume), backward rolling only (PIT)
  * impact       : ws1_common.slip_bps (piecewise-linear book from the +-1 % / +-5 %
                   cumulative notionals; an UPPER bound on taker concession)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.universal_probe.tsmom_scan import UNIVERSE9, DATA_DIR                       # noqa: E402
from tools.well_gen.ws1_common import SEG_DEV_END, load_bookdepth, slip_bps            # noqa: E402
from tools.well_gen.wf1_run import MAKER, TAKER, sharpe, H                             # noqa: E402

OUTD = ROOT / "autoresearch" / "well_cap1"; REP = OUTD / "reports"
REP.mkdir(parents=True, exist_ok=True)
# wc1 W1 walk-forward fold cuts (spec S0 (b)); SEG_DEV_END closes the last fold.
FOLD_CUTS = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-04-26"),
             pd.Timestamp("2023-08-19")]
BD_START = pd.Timestamp("2023-01-01")           # bookDepth overlap window start


# ─────────────────────────── liquidity panel ───────────────────────────
def load_dv(symbols=UNIVERSE9, dev_end=SEG_DEV_END) -> pd.DataFrame:
    """4h dollar-volume panel, **cut at dev_end on load** (frozen-window trap, spec S0 (a)).

    Returns long frame [sym, ts, close, vol_base, dv]; dv = Volume x Close (USD per 4h bar).
    """
    rows = []
    for s in symbols:
        a = np.load(DATA_DIR / f"{s}_4hour.npy")
        ts = pd.to_datetime(a[:, 0], unit="s")
        keep = ts < dev_end                                   # <- the cut, before anything else
        rows.append(pd.DataFrame({"sym": s, "ts": ts[keep], "close": a[keep, 4],
                                  "vol_base": a[keep, 5]}))
    d = pd.concat(rows, ignore_index=True)
    d["dv"] = d.vol_base * d.close
    return d.sort_values(["sym", "ts"]).reset_index(drop=True)


def trailing_dv(dv: pd.DataFrame, window: int = 90 * 6, min_periods: int = 30) -> pd.DataFrame:
    """PIT trailing median DV per symbol (window in 4h bars; 90d = 540 bars), shifted by one
    bar so the value at ts uses only bars strictly before ts."""
    d = dv.sort_values(["sym", "ts"]).copy()
    d["dv_trail"] = (d.groupby("sym").dv
                     .transform(lambda s: s.rolling(window, min_periods=min_periods)
                                .median().shift(1)))
    return d


def fold_of(ts, cuts=FOLD_CUTS) -> np.ndarray:
    """W1 walk-forward fold index (0..len(cuts)) for a timestamp array."""
    t = pd.DatetimeIndex(ts)
    out = np.zeros(len(t), int)
    for c in cuts:
        out += (t >= c).astype(int)
    return out


# ─────────────────────────── book depth ───────────────────────────
def bookdepth_4h(clock_col="hour") -> pd.DataFrame:
    """bookDepth hourly panel -> per (sym, 4h bar) mean n1 / n5 notional (both sides averaged),
    on the same 4h grid the W1 carrier decides on."""
    b = load_bookdepth()
    b["ts4"] = b[clock_col].dt.floor("4h")
    g = b.groupby(["sym", "ts4"]).agg(
        bid1=("bid1_med", "mean"), ask1=("ask1_med", "mean"),
        bid5=("bid5_med", "mean"), ask5=("ask5_med", "mean"),
        n_hours=("hour", "size")).reset_index()
    g["n1"] = 0.5 * (g.bid1 + g.ask1)
    g["n5"] = 0.5 * (g.bid5 + g.ask5)
    return g.rename(columns={"ts4": "ts"})


def impact_bps(Q, n1, n5):
    """Taker concession (bps) for clip Q against the piecewise-linear book (ws1 instrument).
    Both sides are averaged upstream, so this is the symmetric round-of-one-leg cost."""
    return slip_bps(Q, n1, n5)


# ─────────────────────────── io ───────────────────────────
def write_tsv(rows, path):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False); return df


def md(df, floatfmt=4):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(df.columns)
    f = lambda v: (f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v))
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])
