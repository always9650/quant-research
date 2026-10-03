"""Stage 0 — materialize raw OHLCV npy + build the universe manifest.

This is the *transfer* + *classification* step of the distribution-stable
dataset campaign. One pass over the full TW daily universe
(``tw_daily.bars``, 1443 symbols) via :class:`DataLoader` (``force_raw``):

  1. materialize a per-symbol label-agnostic canonical store
     ``Datas/{SYMBOL}_1day_OHLCV.npy`` (raw OHLC + Volume; Date kept as datetime
     so downstream tools re-derive labels/features cleanly), plus a per-file
     ``{stem}.txt`` column list — same convention as ``tools/process2npy.py``;
  2. compute per-symbol summary stats (first/last bar, n_bars, CAGR, annualized
     vol, board .TW/.TWO, IPO late-entry flag, behaviour archetype) and write a
     manifest CSV/JSON.

The manifest is the single source of truth for Stage 1's L1 universe-composition
axis (full vs balanced; include vs exclude late-entry IPOs).

Design notes
------------
* DB access goes through ``DataLoader._get_engine()`` (python-dotenv) — never
  reads ``.env`` directly (saga rule).
* "raw OHLC" above is the *intent*, not a verified property: ``tw_daily.bars``
  tags each row's basis in ``price_basis`` and almost every historical row is
  still NULL = unknown (HH-132/HH-290). The summary json records the
  distribution under ``price_basis_rows`` (rows that reached the npy) plus
  ``price_basis_rows_dropped`` and ``symbols_reused_npy``, so a manifest can be
  dated against the user's rebuild. See ``modules/tw_price_basis.py``.
* ``--skip-existing`` re-reads the npy instead of re-hitting the private cloud.
  It cannot be memory-mapped: ``Date`` is a datetime, so ``to_numpy()`` always
  writes an object array, and object dtype is not mmap-able.
* Survivorship reality (verified 2026-06-30): ``tw_daily.bars`` holds only ~7
  delisted symbols → it is a survivor-biased snapshot. The campaign's
  composition-drift lever is therefore IPO left-truncation (late entry), the
  mirror image of delisting. See ``late_entry``.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/build_universe.py \
        --train-end 2022-01-01 --datas-dir Datas --skip-existing
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from typing import NamedTuple

warnings.filterwarnings("ignore")  # silence pandas PerformanceWarning / BLAS noise

# Allow running from the tools/ subtree.
sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd
from sqlalchemy import text

from modules.params import Hyperparameters
from modules.load_data import DataLoader

TRADING_DAYS = 252


# ── archetype thresholds (from project_tw_supervised_bias_variance balanced sampling) ──
# 強漲勢 (strong-trend): CAGR >= 15%
# 平穩低波 (calm low-vol): annualized vol <= 28% and not strong-trend
# 震盪 (choppy): |CAGR| < 5% and vol > 30%
# other: everything else
def classify_archetype(cagr: float, vol: float) -> str:
    if not (math.isfinite(cagr) and math.isfinite(vol)):
        return "unknown"
    if cagr >= 0.15:
        return "strong_trend"
    if vol <= 0.28:
        return "calm_lowvol"
    if abs(cagr) < 0.05 and vol > 0.30:
        return "choppy"
    return "other"


# ── corporate-action back-adjustment (TW total-return reconstruction) ──
# TW enforces a ±10% daily price limit on the *reference* price. On a normal day
# reference = previous close, so close-to-close simple return ∈ [-10%, +10%].
# The ONLY way |simple return| exceeds 10% is a reference-price reset = corporate
# action (ex-dividend / split / 減資 capital reduction) or a bad tick. We detect
# in SIMPLE-return space (not log: a real limit-down is exactly -10% → log
# -0.1054, which a symmetric log threshold would wrongly flag) and multiplicatively
# back-adjust so the event-day adjusted return is ~0 — i.e. assume the full >10%
# gap is the corporate action. Without per-event dividend data this is the
# standard OHLC-only total-return reconstruction; it slightly over-smooths an
# ex-div day that ALSO moved with the market (bounded by ≤10%, ≤~2 events/yr).
CORP_ACTION_THR = 0.105  # simple-return magnitude above this ⇒ corporate action


def back_adjust_ohlcv(df: pd.DataFrame, thr: float = CORP_ACTION_THR):
    """Return (adjusted_df, n_events). Prices (O/H/L/C) are multiplied by a
    piecewise-constant back-adjust factor anchored at the latest bar (factor=1);
    Volume left raw. Operates on a Date-sorted copy."""
    df = df.sort_values("Date").reset_index(drop=True)
    close = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)
    n = len(close)
    factor = np.ones(n)
    cum = 1.0
    n_events = 0
    # walk backward; on a corporate-action gap scale everything earlier
    for i in range(n - 1, 0, -1):
        factor[i] = cum
        prev = close[i - 1]
        if prev and np.isfinite(prev) and np.isfinite(close[i]):
            simple = close[i] / prev - 1.0
            if abs(simple) > thr:
                cum *= close[i] / prev  # make earlier prices continuous w/ bar i
                n_events += 1
    factor[0] = cum
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float) * factor
    return out, n_events


def per_symbol_stats(df: pd.DataFrame) -> dict:
    """CAGR + annualized vol from a raw daily OHLCV frame (needs Date, Close)."""
    df = df.sort_values("Date").reset_index(drop=True)
    close = pd.to_numeric(df["Close"], errors="coerce").replace(0, np.nan)
    dates = pd.to_datetime(df["Date"])
    n = int(len(df))
    first_t, last_t = dates.iloc[0], dates.iloc[-1]
    years = max((last_t - first_t).days / 365.25, 1e-9)

    c0, c1 = close.dropna().iloc[0], close.dropna().iloc[-1]
    cagr = (c1 / c0) ** (1.0 / years) - 1.0 if c0 > 0 else float("nan")
    logret = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
    vol = float(logret.std() * math.sqrt(TRADING_DAYS))

    return {
        "n_bars": n,
        "first_t": first_t.date().isoformat(),
        "last_t": last_t.date().isoformat(),
        "years": round(years, 3),
        "cagr": float(cagr),
        "vol_annual": vol,
    }


def list_daily_symbols(loader: DataLoader) -> list:
    q = text('SELECT DISTINCT symbol FROM tw_daily.bars ORDER BY symbol')
    return pd.read_sql(q, loader._get_engine())["symbol"].astype(str).tolist()


def build_hp(enable_volume: bool) -> Hyperparameters:
    hp = Hyperparameters()
    hp.data.kline_freq = "1DAY"
    hp.data.processor_version = "v3"
    hp.data.enable_data_process = False  # raw export path
    hp.data.enable_data_volume = enable_volume
    return hp


def transfer_one(loader: DataLoader, symbol: str, datas_dir: str,
                 enable_volume: bool, skip_existing: bool, back_adjust: bool):
    """Materialize one symbol's canonical npy + return (frame, n_events).

    The canonical store is total-return back-adjusted by default: 99% of symbols
    carry visible ex-div/split gaps, which only makes sense on unadjusted input.
    But whether the input IS unadjusted is a per-row property of
    `tw_daily.bars.price_basis`, not a property of the table (HH-132/HH-290) —
    `DataLoader.get_tw_daily_kline` RAISES on rows already marked `'adjusted'`
    for exactly that reason (dropping them would leave a holed mixed-basis
    series baked into the npy), while NULL (unknown) rows still flow through
    here. `main()` records the distribution in the manifest summary so an npy
    written today can be told apart from one written after the user runs
    NetGetStocks `scripts/rebuild_tw_daily_raw.py`.

    Returns (None, 0) if no data. Re-uses an existing npy when ``skip_existing``
    (n_events reported as -1 since the gap was already removed at write time);
    that frame carries no basis record, which is why ``main()`` counts it as a
    reused SYMBOL rather than as rows of any basis.
    """
    suffix = "_OHLCV" if enable_volume else "_raw"
    stem = f"{symbol.upper()}_1day{suffix}"
    npy_path = os.path.join(datas_dir, f"{stem}.npy")
    txt_path = os.path.join(datas_dir, f"{stem}.txt")

    if skip_existing and os.path.exists(npy_path) and os.path.exists(txt_path):
        cols = [l.strip() for l in open(txt_path) if l.strip()]
        # 刻意不帶 mmap_mode：`Date` 是 datetime，所以 `to_numpy()` 寫出的一定是 object
        # 陣列，而 object dtype 無法 memory-map（`np.load` 直接 ValueError）。帶著
        # mmap_mode 的話這條 --skip-existing 分支從來沒有跑成功過（HH-302 測試發現）。
        arr = np.load(npy_path, allow_pickle=True)
        df = pd.DataFrame(np.asarray(arr), columns=cols)
        df["Date"] = pd.to_datetime(df["Date"])
        return df, -1

    # load_stocks(force_raw=True) returns SQL when npy absent; DataLoader keeps
    # ['Date','Open','High','Low','Close'(+'Volume' if enable_data_volume)].
    raw = None
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and df is not None and not df.empty:
            raw = df
            break
    if raw is None:
        return None, 0

    n_events = 0
    out = raw.copy()
    if back_adjust:
        out, n_events = back_adjust_ohlcv(out)

    with open(txt_path, "w") as f:
        for c in out.columns:
            f.write(f"{c}\n")
    np.save(npy_path, out.to_numpy())
    return out, n_events


class BasisTally(NamedTuple):
    """`scan_symbols` → `build_summary` 之間的口徑彙總。

    `counts` 與 `dropped` 的單位是**列數**，`symbols_reused_npy` 是**檔數**——三者
    具名傳遞，以免日後增刪或換序時型別檢查與測試都抓不到（HH-310 LOW-2）。
    """

    counts: dict
    dropped: dict
    symbols_reused_npy: int


def split_basis_counts(read_basis: dict) -> tuple[dict, dict]:
    """Split one read's basis distribution into (reached_npy, dropped) counts.

    ``counts`` in the attrs record is the distribution *before* filtering, so the
    rows ``enforce_basis`` dropped are not in the npy; counting them under
    ``price_basis_rows`` would credit the artifact with rows it does not hold —
    and that column's whole purpose is dating the artifact against the user's
    rebuild. A basis absent from ``accept`` (including a misspelled value) is
    dropped by definition.
    """
    accepted = set(read_basis["accept"])
    kept, dropped = {}, {}
    for k, v in read_basis["counts"].items():
        bucket = kept if k in accepted else dropped
        bucket[k] = int(v)
    return kept, dropped


def scan_symbols(loader: DataLoader, symbols: list, *, datas_dir: str,
                 enable_volume: bool, skip_existing: bool, back_adjust: bool,
                 train_end: pd.Timestamp) -> tuple[list, BasisTally]:
    """Materialize every symbol and return (manifest_rows, basis_bookkeeping)."""
    rows = []
    basis_counts: dict = {}
    basis_dropped: dict = {}
    symbols_reused_npy = 0
    for i, sym in enumerate(symbols, 1):
        df, n_events = transfer_one(loader, sym, datas_dir, enable_volume,
                                    skip_existing, back_adjust)
        if df is None:
            print(f"  [{i}/{len(symbols)}] {sym}: EMPTY, skipped", flush=True)
            continue
        # 從 npy 讀回來的（--skip-existing，或 load_stocks 自己找到既有 cache）沒有口徑
        # 紀錄，所以它既不是 raw 也不是 unknown，而是「這一輪沒有重讀 DB」——那是**檔數**，
        # 單位與列數不同，所以記在獨立的 symbols_reused_npy、不混進 price_basis_rows。
        read_basis = df.attrs.get("price_basis")
        if read_basis:
            kept, dropped = split_basis_counts(read_basis)
            for src, dst in ((kept, basis_counts), (dropped, basis_dropped)):
                for k, v in src.items():
                    dst[k] = dst.get(k, 0) + v
        else:
            symbols_reused_npy += 1
        st = per_symbol_stats(df)
        board = "two" if sym.lower().endswith(".two") else (
            "tw" if sym.lower().endswith(".tw") else "other")
        rows.append({
            "symbol": sym,
            "board": board,
            "late_entry": bool(pd.to_datetime(st["first_t"]) >= train_end),
            "archetype": classify_archetype(st["cagr"], st["vol_annual"]),
            "n_corp_actions": int(n_events),
            **st,
        })
        if i % 100 == 0 or i == len(symbols):
            print(f"  [{i}/{len(symbols)}] processed", flush=True)
    return rows, BasisTally(counts=basis_counts, dropped=basis_dropped,
                            symbols_reused_npy=symbols_reused_npy)


def build_summary(man: pd.DataFrame, *, back_adjust: bool, train_end: str,
                  basis: BasisTally) -> dict:
    return {
        "n_symbols": int(len(man)),
        "by_board": man["board"].value_counts().to_dict(),
        "late_entry": int(man["late_entry"].sum()),
        "by_archetype": man["archetype"].value_counts().to_dict(),
        "cagr_median": float(man["cagr"].median()),
        "vol_median": float(man["vol_annual"].median()),
        "back_adjust": back_adjust,
        "price_basis_rows": basis.counts,              # 列數，只計進了 npy 的列
        "price_basis_rows_dropped": basis.dropped,     # 列數，口徑不被接受而未進 npy
        "symbols_reused_npy": basis.symbols_reused_npy,  # 檔數，這一輪沒有重讀 DB
        "corp_actions_total": int(man["n_corp_actions"].clip(lower=0).sum()),
        "symbols_with_corp_action": int((man["n_corp_actions"] > 0).sum()),
        "train_end": train_end,
    }


def parse_args():
    ap = argparse.ArgumentParser(description="Stage 0: transfer raw npy + manifest")
    ap.add_argument("--train-end", default="2022-01-01",
                    help="late-entry boundary: first_t >= this → late_entry")
    ap.add_argument("--datas-dir", default="Datas")
    ap.add_argument("--out", default=None,
                    help="manifest path stem (default autoresearch dir)")
    ap.add_argument("--limit", type=int, default=0, help="smoke-test: first N symbols")
    ap.add_argument("--no-volume", action="store_true",
                    help="export _raw (OHLC only) instead of _OHLCV")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse existing npy instead of re-querying DB")
    ap.add_argument("--no-back-adjust", action="store_true",
                    help="store raw unadjusted prices (default: total-return "
                         "back-adjust corporate-action gaps)")
    return ap.parse_args()


def main():
    args = parse_args()
    back_adjust = not args.no_back_adjust
    enable_volume = not args.no_volume
    os.makedirs(args.datas_dir, exist_ok=True)
    hp = build_hp(enable_volume)
    loader = DataLoader(hp)

    symbols = list_daily_symbols(loader)
    if args.limit:
        symbols = symbols[: args.limit]
    print(f"universe: {len(symbols)} daily symbols  "
          f"(suffix={'_OHLCV' if enable_volume else '_raw'}, "
          f"back_adjust={back_adjust})", flush=True)

    rows, basis = scan_symbols(
        loader, symbols, datas_dir=args.datas_dir, enable_volume=enable_volume,
        skip_existing=args.skip_existing, back_adjust=back_adjust,
        train_end=pd.to_datetime(args.train_end))

    man = pd.DataFrame(rows)
    out_stem = args.out or os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable", "universe_manifest")
    os.makedirs(os.path.dirname(out_stem), exist_ok=True)
    man.to_csv(out_stem + ".csv", index=False)

    summary = build_summary(man, back_adjust=back_adjust,
                            train_end=args.train_end, basis=basis)
    with open(out_stem + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== manifest summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"\n-> {out_stem}.csv")
    print(f"-> {out_stem}_summary.json")


if __name__ == "__main__":
    main()
