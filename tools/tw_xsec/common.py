"""Shared plumbing for the tw_stock_xsec_daily campaign.

Three invariants this module exists to enforce (design.md §7 red lines):

1. **No lookahead.** The ranking signal must be observable strictly BEFORE the
   buy window opens. `assert_no_lookahead()` is called by every board builder;
   G0 produced a +135bps phantom edge by violating this (same shape as L-S3-01).
2. **Dual-track prices.** Boards are ranked on RAW quotes (what an investor
   actually saw on the leaderboard); returns/labels use back-adjusted prices
   (total return). Mixing them turns every ex-dividend day into a fake crash.
   HH-132/HH-290 caveat: `Panels.raw_*` is the DB column, whose basis is
   `meta['price_basis']` -- `'raw'`, `'adjusted'`, or NULL = unknown. Until the
   user runs NetGetStocks `scripts/rebuild_tw_daily_raw.py`, almost every
   historical row is NULL, so "RAW quotes" is the track's INTENT, not a
   verified property. See `modules/tw_price_basis.py`.
3. **Time-window filtering by wall clock, never by row number.** tw_min.klines
   bars are NOT backfilled before ~2025, so `rn <= 30` is not "09:01-09:30".
   Also: `ts` carries Taipei wall-clock under a (wrong) UTC label -- never
   convert timezones.
"""
from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.db import get_engine  # noqa: E402,F401  re-export（HH-705 移到 modules/）
from modules.input_pin import frame_sha256, verify_content, verify_file  # noqa: E402
from modules.tw_price_basis import (ACCEPT_RAW_OR_UNKNOWN, enforce_basis,  # noqa: E402
                                    select_list)
from tools.feature_diagnostics.dist_stable.build_universe import back_adjust_ohlcv  # noqa: E402

# ── cost book (design.md §2 decision 7) ────────────────────────────────────
# TWSE: 0.30% transaction tax on the sell leg + 0.1425% brokerage each way.
TAX_BPS = 30.0
FEE_BPS_FULL = 14.25
COST_TIERS = {           # label -> round-trip bps
    "no_discount": TAX_BPS + FEE_BPS_FULL * 2 * 1.00,   # 58.5
    "disc_60pct": TAX_BPS + FEE_BPS_FULL * 2 * 0.60,    # 47.1
    "disc_28pct": TAX_BPS + FEE_BPS_FULL * 2 * 0.28,    # 38.0
}
PRIMARY_COST_BPS = COST_TIERS["no_discount"]

# ── hygiene floor (tw_universe_gate: the only defensible pool rule) ────────
MIN_PRICE = 5.0
MIN_LIQ_TWD = 2e7        # 20d median turnover
LIQ_WINDOW = 20


@dataclass
class Panels:
    """Wide (date x symbol) panels, all sharing one index/columns."""

    raw_close: pd.DataFrame          # RAW quotes -> board construction only
    raw_high: pd.DataFrame
    raw_low: pd.DataFrame
    volume: pd.DataFrame
    adj_close: pd.DataFrame          # back-adjusted -> returns/labels only
    adj_open: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def turnover(self) -> pd.DataFrame:
        # tw_daily close, basis NULL = unknown (HH-132). Kept verbatim: every frozen
        # reading was produced on it. The raw-track version is `hygiene_mask(("turnover_raw",), px)`.
        return self.volume * self.raw_close

    @property
    def raw_return(self) -> pd.DataFrame:
        """Simple close-to-close return on RAW quotes = what the board shows."""
        return self.raw_close / self.raw_close.shift(1) - 1.0

    def hygiene_mask(self, fixes: tuple[str, ...] | list[str],
                     px_last: pd.DataFrame | None = None) -> pd.DataFrame:
        """Hygiene floor. `fixes` has no default (HH-947): a Panels carries no
        `px_last`, so a bare call could only ever fall back to the old floor.

        `fixes`   -- subset of `HYGIENE_FIXES`; `LEGACY_POOL` reproduces the
                     published floor bit for bit. Most callers want `pool_mask`.
        `px_last` -- `px_last_aligned(p, ex)`, required by any fix: "turnover_raw"
                     multiplies volume by it, "floor_raw_prev" reads it at t-1.
        """
        bad = set(fixes) - set(HYGIENE_FIXES)
        if bad:
            raise ValueError(f"unknown hygiene fixes {sorted(bad)}; allowed {HYGIENE_FIXES}")
        if fixes and px_last is None:
            raise ValueError(f"hygiene fixes {tuple(fixes)} need px_last "
                             "(px_last_aligned(p, ex)); pass fixes=LEGACY_POOL for the old floor")
        turn = self.volume * px_last if "turnover_raw" in fixes else self.turnover
        floor = px_last.shift(1) if "floor_raw_prev" in fixes else self.raw_close
        liq = turn.rolling(LIQ_WINDOW).median()
        return (
            self.volume.gt(0)
            & floor.ge(MIN_PRICE)
            & liq.ge(MIN_LIQ_TWD)
            & self.raw_return.notna()
        )


def norm_symbol(s) -> str:
    """tw_daily uses '2330.TW'/'xxxx.TWO'; tw_min uses bare '2330'."""
    # .TWO must be stripped BEFORE .TW: the old order turned '3081.two' into
    # '3081O', so every OTC name silently failed to align with tw_min and the
    # campaign universe was 408 instead of 580 (found 2026-09-03).
    return str(s).upper().replace(".TWO", "").replace(".TW", "")


def load_daily_panels(start: str = "2015-01-01", engine=None,
                      end: str | None = None,
                      accept_basis=ACCEPT_RAW_OR_UNKNOWN,
                      expect_content_sha256: str | None = None) -> Panels:
    """Load tw_daily.bars and build both price tracks.

    `raw_*` IS NOT VERIFIED RAW. Those panels carry the DB's `open`/`high`/
    `low`/`close` as stored, and HH-132 established that the column's basis is
    whatever `price_basis` says: `'raw'`, `'adjusted'`, or NULL = unknown.
    NULL is the status quo for almost every historical row until the user runs
    NetGetStocks `scripts/rebuild_tw_daily_raw.py`. The distribution actually
    read is recorded in `meta['price_basis']`; the field name is the undeclared
    assumption that produced bug (a) (`instrument_fixes.yaml` 2b3e341, L-OP07)
    and it is kept only because 17 call sites and 31 closed lessons are indexed
    on it. A caller that needs verified raw passes
    `accept_basis=modules.tw_price_basis.ACCEPT_RAW_ONLY` and gets a loud
    `PriceBasisError` instead.

    `'adjusted'` rows are rejected by default, and rejecting them RAISES rather
    than dropping the rows: `back_adjust_ohlcv` below scales earlier bars by the
    corporate-action gaps it finds in `Close`, so handing it an already-adjusted
    series double-adjusts it silently -- but handing it the surviving rows is no
    better, because a panel with those rows carved out is a holed mixed-basis
    series, not a raw one, and the gaps it then "finds" include the holes. The
    caller has to choose (`tw_min.klines`, or recompute). The adjusted track is
    deliberately recomputed from `Close` rather than read from the DB's
    `adj_close`, which is an as-of value (dedup is `ON CONFLICT DO NOTHING`, so
    old rows keep the adjusted price that was true at `ingested_at`).

    `end` is an inclusive right-hand bound. Without it the read goes "to now"
    against the live DB, so every count derived from it -- including the ones a
    caller only prints, such as `meta['n_symbols']` -- drifts between runs and
    `code_hash` pins nothing.

    `end` is applied in SQL, i.e. BEFORE `back_adjust_ohlcv`, whose factor is
    anchored at the last bar it is handed. So `end` also moves the back-adjust
    anchor: for a symbol with a corporate action after `end`, the whole
    `adj_close` / `adj_open` LEVEL is multiplied by a constant. Three separate
    things follow; they do NOT add up to a blanket all-clear:

      * a ratio taken inside one adjusted track is unaffected by `end`;
      * the `adj_close / raw_close` factors built on this loader
        (`build_exec.attach_adjust_factor`, `g1_baselines`' `facd`) neither
        accept nor pass `end` -- `build_exec.py` hands this loader `start`
        only. THAT is why no existing artifact needs regenerating; it is not
        a claim about what their readers go on to do;
      * a ratio MIXING the exec cache's adjusted columns with a freshly
        loaded `Panels` track already carries a per-symbol constant, for the
        independent reason that the two were anchored at different dates and
        `g0_census.align` only reindexes. That is a standing red line, not
        something `end` introduces -- see `tools/tw_strong_move/common.py`.

    Take an absolute level off the adjusted track and it will move with `end`.

    `end` bounds the read but does not pin its CONTENT: one run of
    `rebuild_tw_daily_raw.py` rewrites historical `close` and every pool built
    on it moves with no commit here (HH-775 #12). `meta['content_sha256']` is a
    hash of the symbol/date/OHLCV rows read (after `enforce_basis`, sorted); record
    it in T0, and pass it back as `expect_content_sha256` (full or >= 12-hex
    prefix) to make a re-run raise `modules.input_pin.InputPinError` instead.
    """
    engine = engine or get_engine()
    # `adj_close` 刻意不選：它是 as-of 值（寫入當時的還原價，之後的除權息不回填），
    # 所以 adj 軌仍由 `back_adjust_ohlcv` 從 raw 重算，不讀那一欄。
    sql = ("SELECT symbol,date,open,high,low,close,volume,"
           f"{select_list(engine, with_adj_close=False)} "
           "FROM tw_daily.bars WHERE date >= :s")
    params = {"s": start}
    if end is not None:
        sql += " AND date <= :e"
        params["e"] = end
    df = pd.read_sql(text(sql), engine, params=params)
    df.columns = ["Symbol", "Date", "Open", "High", "Low", "Close", "Volume",
                  "price_basis"]
    df = enforce_basis(df, accept=accept_basis, site="tw_xsec.load_daily_panels")
    basis_meta = df.attrs["price_basis"]
    df["Date"] = pd.to_datetime(df["Date"])
    # basis labels are already in meta (and dropped by enforce_basis); the pin is
    # over what the pool is computed from: symbol, date, OHLCV.
    content_sha = frame_sha256(
        df[["Symbol", "Date", "Open", "High", "Low", "Close", "Volume"]]
        .astype({"Symbol": str, "Open": "float64", "High": "float64",
                 "Low": "float64", "Close": "float64", "Volume": "float64"}),
        ["Symbol", "Date"])
    verify_content(content_sha, expect_content_sha256,
                   f"tw_daily.bars start={start} end={end}")
    df["sym"] = df.Symbol.map(norm_symbol)

    parts, n_events = [], 0
    for _, g in df.groupby("Symbol", sort=False):
        a, n = back_adjust_ohlcv(g)
        a["sym"] = g["sym"].iloc[0]
        parts.append(a)
        n_events += n
    adj = pd.concat(parts, ignore_index=True)

    pv = lambda f, c: f.pivot_table(index="Date", columns="sym", values=c)  # noqa: E731
    return Panels(
        raw_close=pv(df, "Close"), raw_high=pv(df, "High"), raw_low=pv(df, "Low"),
        volume=pv(df, "Volume"),
        adj_close=pv(adj, "Close").replace(0, np.nan),
        adj_open=pv(adj, "Open").replace(0, np.nan),
        meta={"n_symbols": df.sym.nunique(), "n_rows": len(df),
              "corp_action_events": n_events, "start": start, "end": end,
              "price_basis": basis_meta, "content_sha256": content_sha},
    )


def assert_no_lookahead(signal: pd.DataFrame, buy_slot: str) -> None:
    """Guard the red line that produced G0's phantom +135bps.

    `buy_slot` names the earliest execution window the signal will drive:
      'am' -> buy at 09:01-09:30 of day t; only info up to close(t-1) is legal.
      'pm' -> buy at 13:00-13:25 of day t; info up to 13:00(t) is legal.

    The signal frame must carry, on row t, only values derivable from that
    information set. We cannot verify that from values alone, so callers tag
    the frame via `signal.attrs['known_at']`; this asserts the tag is coherent.
    """
    known_at = signal.attrs.get("known_at")
    if known_at is None:
        raise AssertionError(
            "signal frame is missing .attrs['known_at']; tag it with one of "
            "'close_t_minus_1' / 'intraday_1300_t' before ranking"
        )
    legal = {"am": {"close_t_minus_1"},
             "pm": {"close_t_minus_1", "intraday_1300_t"}}[buy_slot]
    if known_at not in legal:
        raise AssertionError(
            f"lookahead: signal known at {known_at!r} cannot drive a {buy_slot!r} "
            f"buy window (legal: {sorted(legal)})"
        )


def board_turnover_prev(p: Panels) -> pd.DataFrame:
    """Turnover leaderboard as of close(t-1). Legal for both am and pm buys."""
    s = p.turnover.shift(1)
    s.attrs["known_at"] = "close_t_minus_1"
    return s


def board_regular_prev(p: Panels, ex: dict, N: int, W: int, d: int,
                       pool_def: str = "aprime",
                       fixes: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    """Regular-member board (design §5.11): as of close(t-1), how many of the
    last W trading days did the name sit in the turnover top-N?

    Day-s membership = `board_turnover_prev` ranked under `pool_mask(pool_def, fixes)`
    at s (no `V.notna()` term -- that would need s+1 data). Row t counts the
    memberships of rows t-W..t-1, so everything is known by close(t-1). Names
    with fewer than `d` appearances are NaN (not in the pool); ties in the count
    are broken by turnover(t-1), so "take the top N by appearance days" is
    well-defined when more than N names qualify.
    """
    tb = board_turnover_prev(p)
    ok = pool_mask(p, ex, pool_def, fixes=fixes)
    member = tb.where(ok).rank(axis=1, ascending=False, method="first").le(N)
    cnt = member.astype(float).shift(1).rolling(W, min_periods=W).sum()
    tie = tb.rank(axis=1, ascending=True, pct=True).fillna(0.0) * 0.5   # in [0, .5]
    s = (cnt + tie).where(cnt.ge(d))
    s.attrs["known_at"] = "close_t_minus_1"
    return s


def board_change_prev(p: Panels) -> pd.DataFrame:
    """Percent-change leaderboard as of close(t-1), on RAW quotes."""
    s = p.raw_close.shift(1) / p.raw_close.shift(2) - 1.0
    s.attrs["known_at"] = "close_t_minus_1"
    return s


def board_change_intraday(p: Panels, preclose_raw: pd.DataFrame,
                          prev_close: pd.DataFrame | None = None) -> pd.DataFrame:
    """Percent-change as of 13:00 of day t (needs the 1min pre-close panel).

    Default denominator is tw_daily `raw_close(t-1)` -- a different price track
    from the 1min numerator (TWD-LBL-005). Pass `prev_close=same_track_prev_close(p, ex)`
    for the same-track version; the default is kept so frozen readings reproduce."""
    den = p.raw_close.shift(1) if prev_close is None else prev_close
    s = preclose_raw / den - 1.0
    s.attrs["known_at"] = "intraday_1300_t"
    return s


def top_n_members(signal: pd.DataFrame, mask: pd.DataFrame, n: int,
                  buy_slot: str) -> pd.DataFrame:
    """Boolean membership frame for the top-n names of `signal` under `mask`."""
    assert_no_lookahead(signal, buy_slot)
    ranked = signal.where(mask).rank(axis=1, ascending=False, method="first")
    return ranked.le(n)


# ── pool definitions (design.md §5.8, Study A′) ───────────────────────────
# "legacy"  = Study A(408) pool: hygiene floor + the three execution windows
#             printed on day t.  Kept verbatim so A(408) stays reproducible.
# "aprime"  = §5.8: legacy AND (1) every one of the past COMPLETE_DAYS trading
#             days has a 1min bar for the name, AND (2) the name is not sitting
#             at the limit-up at the 13:00 decision snapshot (p1300 / hi1300).
#             §5.8.3: no daily-bar rule (close==high, +9.5%) is used here.
POOL_DEFS = ("legacy", "aprime")
COMPLETE_DAYS = 20
LIMIT_UP_PCT = 0.095

# ── pool corrections (HH-775; the DEFAULT since HH-947, PLATFORM_VERSION 1.13.0) ──
# Each fix re-sources ONE term onto `px_last`, the 1min track's last print of the
# day (`build_exec.py`; == `Datas/tw_min_close_panel.pkl["last"]`), whose basis is
# raw by construction -- unlike tw_daily close, whose basis is NULL = unknown.
#   "turnover_raw"    liq = median20(volume(t) * px_last(t))   TWD-DAT-002 fixT (C-5)
#   "floor_raw_prev"  `>= 5` reads px_last(t-1)                TWD-DAT-002 fixB (L-OP07)
#   "lock_same_track" locked_at_1300 over px_last(t-1)         TWD-LBL-005 §9(b)
# t-1 is always the previous tw_daily row (see `same_track_prev_close`).
# Not covered: `raw_return.notna()` in the hygiene floor (TWD-DAT-002 C-3).
# Default per pool (`DEFAULT_FIXES`): aprime gets all three, legacy/hygiene the first
# two (no 13:00 lock term). Every published reading predates the flip and is
# reproduced by passing `fixes=LEGACY_POOL` (`same_track=False`) explicitly;
# `tools/tw_xsec/test_pool_legacy_pin.py` pins that bit for bit on real inputs.
POOL_FIXES = ("turnover_raw", "floor_raw_prev", "lock_same_track")
HYGIENE_FIXES = ("turnover_raw", "floor_raw_prev")
LEGACY_POOL: tuple[str, ...] = ()
DEFAULT_FIXES = {"aprime": POOL_FIXES, "legacy": HYGIENE_FIXES}


def pin_kw(fn, **kw):
    """`functools.partial` whose keywords WIN over the caller's.

    For wrappers that inject a pool into a published script: the script now
    spells `fixes=LEGACY_POOL` / `same_track=False` out, and a plain partial
    would let that explicit keyword silently override the injected one."""
    @functools.wraps(fn)
    def inner(*a, **k):
        return fn(*a, **{**k, **kw})
    return inner


def bar_complete_mask(ex: dict, days: int = COMPLETE_DAYS) -> pd.DataFrame:
    """True on (t, sym) iff the name printed 1min bars on each of the last
    `days` trading days INCLUDING t (§5.8.1). `v_day` is NaN exactly when the
    exec cache has no bars for that (sym, date)."""
    has = ex["v_day"].notna().astype(float)
    return has.rolling(days, min_periods=days).sum().ge(days)


def px_last_aligned(p: Panels, ex: dict) -> pd.DataFrame:
    """`ex['px_last']` on `p.raw_close`'s grid; see `attach_px_last` for how to get it."""
    if "px_last" not in ex:
        raise KeyError("ex has no 'px_last' (to_panels() leaves it out by default); "
                       "use tools.tw_xsec.common.attach_px_last(ex, p, ...) or "
                       "to_panels(exec_df, extra=('px_last',)); the old pool "
                       "(fixes=LEGACY_POOL / same_track=False) does not need it")
    return ex["px_last"].reindex(index=p.raw_close.index, columns=p.raw_close.columns)


def same_track_prev_close(p: Panels, ex: dict) -> pd.DataFrame:
    """Previous close on the 1min track = px_last(t-1), the TWD-LBL-005 denominator.

    t-1 is the previous day on `p.raw_close`'s (tw_daily) grid: px_last is reindexed
    first, then shifted -- the same t-1 as `floor_raw_prev` and TWD-DAT-002 s3/s5.
    TWD-LBL-005 `s1_track_displacement.py` shifts on the 1min grid instead, so the
    two differ on the day after an exec-only date (1min bars, no tw_daily row):
    6 such dates in 2019-01..2026-09, 97 locked cells (HH-789)."""
    return px_last_aligned(p, ex).shift(1)


def attach_px_last(ex: dict, p: Panels, source=None,
                   sha256: str | None = None) -> dict:
    """Copy of `ex` with `px_last` added, aligned to `p`.

    `source` is the raw exec frame (`Datas/tw_xsec_exec.pkl` already loaded), or a
    path to `tw_min_close_panel.pkl` (default `Datas/`), optionally pinned by
    `sha256` (`"frozen"` = the E-group value, see `modules.input_pin`)."""
    if source is None:
        source = os.path.join(PROJECT_ROOT, "Datas", "tw_min_close_panel.pkl")
    if isinstance(source, pd.DataFrame):
        last = source.pivot_table(index="d", columns="sym", values="px_last")
    else:
        verify_file(source, sha256)
        last = pd.read_pickle(source)["last"]
    out = dict(ex)
    out["px_last"] = last.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    return out


def locked_at_1300(p: Panels, ex: dict, same_track: bool = True) -> pd.DataFrame:
    """§5.8.2: last print at or before 13:00 sits at the ceiling.

    Decidable at the decision point: uses only p1300 / hi1300 (RAW, day t up to
    13:00) and close(t-1). "At the ceiling" = up >= 9.5% vs close(t-1) and the
    print equals the session high so far (within one tick of rounding).

    Default (HH-947) is px_last(t-1), the same track as p1300 (TWD-LBL-005 §9(b));
    `same_track=False` divides by tw_daily `raw_close(t-1)` (cross-track, the
    published readings)."""
    den = same_track_prev_close(p, ex) if same_track else p.raw_close.shift(1)
    up = ex["p1300"] / den - 1.0
    return (up.ge(LIMIT_UP_PCT) & ex["p1300"].ge(ex["hi1300"] * 0.999)).fillna(False)


def pool_mask(p: Panels, ex: dict, pool_def: str = "legacy",
              fixes: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    """Tradable-universe mask shared by every board builder in the campaign.

    `fixes` (subset of `POOL_FIXES`) picks the HH-775 corrections; None (default)
    = `DEFAULT_FIXES[pool_def]`, the corrected pool. Any fix needs `ex['px_last']`.
    `fixes=LEGACY_POOL` is the published pool, unchanged."""
    if pool_def not in POOL_DEFS:
        raise ValueError(f"pool_def must be one of {POOL_DEFS}, got {pool_def!r}")
    if fixes is None:
        fixes = DEFAULT_FIXES[pool_def]
    bad = set(fixes) - set(POOL_FIXES)
    if bad:
        raise ValueError(f"unknown fixes {sorted(bad)}; allowed {POOL_FIXES}")
    if "lock_same_track" in fixes and pool_def != "aprime":
        raise ValueError("lock_same_track only applies to pool_def='aprime'")
    px = px_last_aligned(p, ex) if fixes else None
    ok = (p.hygiene_mask(tuple(f for f in fixes if f in HYGIENE_FIXES), px)
          & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna())
    if pool_def == "aprime":
        ok = ok & bar_complete_mask(ex) & ~locked_at_1300(
            p, ex, same_track="lock_same_track" in fixes)
    return ok


def locked_limit_up(p: Panels) -> pd.DataFrame:
    """Daily-bar proxy for a sealed limit-up.

    NOTE (G0 §2): this proxy is over-conservative as an "unbuyable" filter --
    55.2% of sealed limit-ups first print the day high after 09:30 and the
    median share of first-30min volume transacting AT the limit is 0.000.
    Use `tools/tw_xsec/build_exec.py` 1min output to decide buyability instead;
    keep this only as a labelling/diagnostic flag.
    """
    return p.raw_return.ge(0.095) & p.raw_close.ge(p.raw_high * 0.999)


def summarize_daily(x: pd.DataFrame, min_names: int = 20) -> dict:
    """Per-day cross-sectional mean series plus the stats G0/G1 report."""
    n_valid = x.notna().sum(axis=1)
    ok = n_valid.ge(min_names)
    d = x.mean(axis=1)[ok]
    sd = x.std(axis=1)[ok].mean()
    se = d.std() / np.sqrt(max(len(d), 1))
    return {
        "days": int(ok.sum()), "n_avg": float(n_valid[ok].mean()),
        "mean_bps": float(d.mean() * 1e4), "t": float(d.mean() / se) if se else np.nan,
        "median_bps": float(d.median() * 1e4), "pos_day": float((d > 0).mean()),
        "sd_xs_bps": float(sd * 1e4),
        "oracle_best_bps": float(x.max(axis=1)[ok].mean() * 1e4),
        "series": d,
    }


def expected_top_k_z(k: int, n_pool: int) -> float:
    """E[mean of the top k order statistics] of n iid standard normals.

    k == 1 uses the Blom approximation E[X_(n:n)] ~ Phi^-1((n-0.375)/(n+0.25)).
    The asymptotic sqrt(2 ln n) overstates this badly at n=100 (3.03 vs 2.50)
    and would understate IC_needed by ~20%, so it is deliberately not used.
    k > 1 uses the tail expectation E[Z | Z > z_q] = phi(z_q)/(1-q), q = 1-k/n.
    """
    from scipy.stats import norm
    if k == 1:
        return float(norm.ppf((n_pool - 0.375) / (n_pool + 0.25)))
    q = 1.0 - k / n_pool
    return float(norm.pdf(norm.ppf(q)) / (1.0 - q))


def ic_needed(base_ret: float, sd_xs: float, cost_bps: float, k: int = 1,
              n_pool: int = 100) -> float:
    """Cross-sectional IC required for a top-k basket to clear `cost_bps`.

    uplift ~ IC * sd_xs * E[z | top-k of n]  (see `expected_top_k_z`).
    Returns the IC at which a top-k basket exactly breaks even.
    """
    return (cost_bps / 1e4 - base_ret) / (sd_xs * expected_top_k_z(k, n_pool))
