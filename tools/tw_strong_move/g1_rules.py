"""G1 -- zero-parameter rule carriers with honest accounting (design.md §5 G1).

Carriers: mom20 / mom60 (common.signals), top-k EW, decision 13:00(t), buy
pm-window VWAP(t), exit pm-window VWAP(t+H). Main cell k=10 / H=20; k=5/20 and
H=10/40 are control arms (no selection on them).

What this adds on top of G0's full-rotation read:
  * PURGE 41 folds (label spans H=20 -> purge >= H+1; red line 7)
  * sticky accounting: a name whose cohort closes on day t+H and that is picked
    again on t+H rolls -- no round trip is charged (turnover = 1 - roll share)
  * slippage: 0.5 x rspc (pm-window sd / mean) per leg, entry day and exit day
  * three cost tiers (58.5 / 47.1 / 38.0 bps) x {no slippage, slippage}
  * random-k null (per fold p95, same accounting) and circular-roll null of the
    signal (>= 20 offsets, L-UNI-06)
  * 0050 same window, UNMASKED (L-TWX08): absolute and relative
  * block bootstrap (block = H) CI on each fold mean and on the 4-fold median
  * buyability audit (pm window at the ceiling) and buyable-only net
  * four checks: per-year / median-per-symbol / %pos / drop fold 4 (2024)
  * day-portfolio drawdown of the overlapping-cohort book (diagnostic)

Gate (design §5, main cell, per carrier):
  median(4 folds, sticky + slippage, 58.5) > median(fold null p95)  AND
  Q1 (second-lowest fold) > 0  AND  net > 0050 same-window in >= 3/4 folds.

    uv run python -m tools.tw_strong_move.g1_rules \
        --cache Datas/tw_strong_move_panels.pkl \
        --out autoresearch/tw_stock_strong_move/reports/g1_rules.tsv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from tools.tw_strong_move.common import (ANN, MIN_NAMES, fwd_ret, load_panels,
                                         random_topk_null, signals, top_k)
from tools.tw_xsec.common import LEGACY_POOL, COST_TIERS, PRIMARY_COST_BPS, pool_mask
from tools.tw_xsec.folds import dev_index, folds
from tools.tw_xsec.g1_baselines import flags

CARRIERS = ("mom20", "mom60")
KS = (5, 10, 20)
HS = (10, 20, 40)
MAIN_K, MAIN_H = 10, 20
PURGE = 41
ROLL_OFFSETS = tuple(range(25, 525, 25))      # 20 circular offsets, all > 2H
BOOT = 1000


# ── accounting ────────────────────────────────────────────────────────────
def cohort_frames(R: pd.DataFrame, M: pd.DataFrame, H: int, rspc: pd.DataFrame,
                  unbuy: pd.DataFrame) -> dict:
    """Per (entry day, name) pieces of one cohort's P&L, all aligned on row t."""
    roll = M & M.shift(-H).fillna(False)                    # picked again at exit
    slip = (0.5 * rspc + 0.5 * rspc.shift(-H)).fillna(rspc.median().median())
    return {"gross": R.where(M), "roll": roll.where(M), "slip": slip.where(M),
            "unbuy": unbuy.where(M)}


def day_net(cf: dict, cost_bps: float, sticky: bool, slippage: bool,
            buyable_only: bool = False) -> pd.Series:
    """Daily cohort mean net return (simple, per H-day trade)."""
    g = cf["gross"]
    if buyable_only:
        g = g.where(~cf["unbuy"].fillna(False).astype(bool))
    paid = (1.0 - cf["roll"].astype(float)) if sticky else 1.0
    c = cost_bps / 1e4 * paid
    if slippage:
        c = c + cf["slip"] * paid
    return (g - c).mean(axis=1)


def ann(mean_trade: float, H: int) -> float:
    return mean_trade * ANN / H * 100


def block_boot(x: np.ndarray, H: int, reps: int, rng) -> tuple[float, float]:
    """5-95% CI of the mean under a moving-block bootstrap, block = H."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2 * H:
        return (np.nan, np.nan)
    nb = int(np.ceil(n / H))
    starts = rng.integers(0, n - H + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(H)[None, None, :]).reshape(reps, -1)[:, :n]
    m = x[idx].mean(axis=1)
    return (float(np.percentile(m, 5)), float(np.percentile(m, 95)))


def fold_stats(s: pd.Series, fold_days: list, H: int, rng, boot=True) -> dict:
    vals, cis = [], []
    for d in fold_days:
        x = s.reindex(d).to_numpy(dtype=float)
        vals.append(ann(np.nanmean(x), H))
        cis.append(tuple(ann(v, H) for v in block_boot(x, H, BOOT, rng)) if boot else (np.nan, np.nan))
    vals = np.array(vals)
    return {"folds": vals, "med": float(np.median(vals)), "q1": float(np.sort(vals)[1]),
            "min": float(vals.min()), "ci": cis,
            "med_ex4": float(np.median(vals[:3]))}


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default="autoresearch/tw_stock_strong_move/reports/g1_rules.tsv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    fl = flags(p, ex)
    unbuy = fl["unbuyable"]
    idx = p.adj_close.index
    dev = dev_index(idx)
    F = folds(len(dev), PURGE)
    fold_days = [dev[f.test] for f in F]
    years = sorted({d.year for d in dev})
    buy, ac, rspc = ex["vwpc"], p.adj_close, ex["rspc"]
    sig = {k: v for k, v in signals(p, ex, same_track=False).items() if k in CARRIERS}
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    dev_days_all = dev[day_ok.reindex(dev).fillna(False).to_numpy()]
    print(f"loaded in {time.time()-t0:.0f}s; DEV {len(dev)} days, PURGE {PURGE}, folds "
          + " ".join(f"f{f.k}={fold_days[i][0].date()}..{fold_days[i][-1].date()}" for i, f in enumerate(F)))
    print(f"pm-window slippage scale rspc: median {float(rspc.stack().median())*1e4:.1f} bps, "
          f"p90 {float(rspc.stack().quantile(.9))*1e4:.1f} bps (x0.5 per leg, two legs)")

    rows = []
    gate_lines = []
    for H in HS:
        R = fwd_ret(buy, ac, H)
        Rp = R.where(ok)
        pool_ew = Rp.mean(axis=1)
        b0050 = R["0050"]
        b_folds = np.array([ann(b0050.reindex(d).mean(), H) for d in fold_days])
        for k in KS:
            # random-k null under the same (sticky, slippage, 58.5) accounting;
            # random picks roll with prob ~k/n, so it is effectively full rotation
            nul = random_topk_null(Rp.loc[dev_days_all].to_numpy(), ok.loc[dev_days_all].to_numpy(),
                                   k, a.draws, rng)
            slip_med = float(rspc.stack().median())
            nul_net = nul - PRIMARY_COST_BPS / 1e4 - slip_med
            null95 = np.array([ann(np.percentile(np.nanmean(nul_net[:, dev_days_all.isin(d)], axis=1), 95), H)
                               for d in fold_days])
            for name, s in sig.items():
                M = top_k(s, ok, k) & day_ok.to_numpy()[:, None]
                cf = cohort_frames(R, M, H, rspc, unbuy)
                main = (k == MAIN_K and H == MAIN_H)
                acc = {}
                for label, sticky, slip, cost in (
                        ("full_58", False, False, COST_TIERS["no_discount"]),
                        ("sticky_58", True, False, COST_TIERS["no_discount"]),
                        ("sticky_slip_58", True, True, COST_TIERS["no_discount"]),
                        ("sticky_slip_47", True, True, COST_TIERS["disc_60pct"]),
                        ("sticky_slip_38", True, True, COST_TIERS["disc_28pct"]),
                        ("gross", False, False, 0.0)):
                    acc[label] = fold_stats(day_net(cf, cost, sticky, slip), fold_days, H, rng,
                                            boot=main or label == "sticky_slip_58")
                buyable = fold_stats(day_net(cf, COST_TIERS["no_discount"], True, True, True),
                                     fold_days, H, rng, boot=False)
                roll_share = float(cf["roll"].loc[dev_days_all].stack().astype(float).mean())
                unbuy_share = float(cf["unbuy"].loc[dev_days_all].stack().astype(float).mean())
                slip_paid = float(cf["slip"].loc[dev_days_all].stack().mean() * 1e4)
                main_s = day_net(cf, COST_TIERS["no_discount"], True, True)
                # circular-roll null of the SIGNAL (timing content vs static tilt)
                roll_vals = []
                n_dev = len(dev)
                s_dev = s.reindex(dev)
                for off in ROLL_OFFSETS:
                    s_r = pd.DataFrame(np.roll(s_dev.to_numpy(), off, axis=0), index=dev, columns=s.columns)
                    M_r = top_k(s_r, ok.reindex(dev), k) & day_ok.reindex(dev).to_numpy()[:, None]
                    cf_r = cohort_frames(R.reindex(dev), M_r, H, rspc.reindex(dev), unbuy.reindex(dev))
                    roll_vals.append([ann(day_net(cf_r, COST_TIERS["no_discount"], True, True)
                                          .reindex(d).mean(), H) for d in fold_days])
                roll_vals = np.array(roll_vals)                     # offsets x folds
                roll95 = np.percentile(roll_vals, 95, axis=0)
                roll_med_of_med = float(np.percentile(np.median(roll_vals, axis=1), 95))
                st = acc["sticky_slip_58"]
                rel = st["folds"] - b_folds
                # four checks
                per_year = {y: ann(main_s.reindex(dev[dev.year == y]).mean(), H) for y in years}
                trades = (cf["gross"] - (COST_TIERS["no_discount"] / 1e4 + cf["slip"])
                          * (1.0 - cf["roll"].astype(float))).loc[dev_days_all]
                per_sym = trades.mean(axis=0).dropna()
                pos_days = float((main_s.reindex(dev_days_all) > 0).mean())
                pos_trades = float((trades.stack() > 0).mean())
                # day-portfolio book: overlapping cohorts, weight 1/(k*H), daily adj-close returns
                W = sum(M.shift(j).fillna(False).astype(float) for j in range(H)) / (k * H)
                r1 = ac.pct_change()
                book = (W.shift(1) * r1).sum(axis=1).reindex(dev_days_all)
                entry_cost = ((COST_TIERS["no_discount"] / 1e4 + cf["slip"]) * (1.0 - cf["roll"].astype(float))
                              ).sum(axis=1).reindex(dev_days_all).fillna(0) / (k * H)
                book = book - entry_cost
                eq = (1 + book.fillna(0)).cumprod()
                dd = (eq / eq.cummax() - 1)
                under = (dd < 0).astype(int)
                # longest underwater run in days
                runs, cur = [], 0
                for v in under.to_numpy():
                    cur = cur + 1 if v else 0
                    runs.append(cur)
                row = dict(
                    carrier=name, k=k, H=H, main=main,
                    gross_med=acc["gross"]["med"], full58_med=acc["full_58"]["med"],
                    sticky58_med=acc["sticky_58"]["med"],
                    ss58_med=st["med"], ss58_q1=st["q1"], ss58_min=st["min"], ss58_med_ex4=st["med_ex4"],
                    ss58_f1=st["folds"][0], ss58_f2=st["folds"][1], ss58_f3=st["folds"][2], ss58_f4=st["folds"][3],
                    ss47_med=acc["sticky_slip_47"]["med"], ss38_med=acc["sticky_slip_38"]["med"],
                    buyable_med=buyable["med"], buyable_q1=buyable["q1"],
                    null95_med=float(np.median(null95)), folds_gt_null=int((st["folds"] > null95).sum()),
                    roll95_med=float(np.median(roll95)), folds_gt_roll=int((st["folds"] > roll95).sum()),
                    roll_medmed95=roll_med_of_med,
                    b0050_med=float(np.median(b_folds)), folds_gt_0050=int((rel > 0).sum()),
                    rel_f1=rel[0], rel_med=float(np.median(rel)),
                    roll_share=roll_share, turnover=1 - roll_share, unbuy_share=unbuy_share,
                    slip_paid_bps=slip_paid,
                    pos_days=pos_days, pos_trades=pos_trades, med_per_sym_bps=float(per_sym.median() * 1e4),
                    n_sym=int(len(per_sym)),
                    book_maxdd=float(dd.min()), book_underwater_days=int(max(runs)),
                    book_ann=float(eq.iloc[-1] ** (ANN / len(eq)) - 1) * 100,
                    **{f"y{y}": v for y, v in per_year.items()},
                    ci_f1_lo=st["ci"][0][0], ci_f1_hi=st["ci"][0][1],
                )
                rows.append(row)
                g1 = (st["med"] > float(np.median(null95))) and (st["q1"] > 0) and ((rel > 0).sum() >= 3)
                tag = "MAIN " if main else "     "
                print(f"\n{tag}{name} k={k} H={H}: gross med {acc['gross']['med']:+6.1f} | full-rot 58.5 {acc['full_58']['med']:+6.1f} "
                      f"| sticky {acc['sticky_58']['med']:+6.1f} | sticky+slip 58.5 med {st['med']:+6.1f} q1 {st['q1']:+6.1f} min {st['min']:+6.1f}"
                      f" | 47.1 {acc['sticky_slip_47']['med']:+6.1f} 38.0 {acc['sticky_slip_38']['med']:+6.1f}")
                print(f"      folds {np.array2string(st['folds'], precision=1, floatmode='fixed')}  "
                      f"CI90 " + " ".join(f"[{lo:+.0f},{hi:+.0f}]" for lo, hi in st["ci"]) +
                      f"  ex-f4 med {st['med_ex4']:+.1f}")
                print(f"      null95/fold {np.array2string(null95, precision=1, floatmode='fixed')} (>{int((st['folds']>null95).sum())}/4)  "
                      f"roll95/fold {np.array2string(roll95, precision=1, floatmode='fixed')} (>{int((st['folds']>roll95).sum())}/4; roll med-of-med p95 {roll_med_of_med:+.1f})")
                print(f"      0050/fold {np.array2string(b_folds, precision=1, floatmode='fixed')}  rel {np.array2string(rel, precision=1, floatmode='fixed')} (>{int((rel>0).sum())}/4)")
                print(f"      roll share {roll_share:.3f} (turnover {1-roll_share:.2f}) | unbuyable {unbuy_share:.3f} buyable-only med {buyable['med']:+.1f} q1 {buyable['q1']:+.1f}"
                      f" | slip paid {slip_paid:.1f} bps/rt | %days>0 {pos_days:.2f} %trades>0 {pos_trades:.2f} | med-per-sym {per_sym.median()*1e4:+.0f} bps (n={len(per_sym)})")
                print(f"      per-year " + " ".join(f"{y}:{v:+.0f}" for y, v in per_year.items()) +
                      f" | book ann {row['book_ann']:+.1f}% maxDD {dd.min()*100:.1f}% underwater max {max(runs)}d")
                if main:
                    gate_lines.append(f"{name}: GATE {'PASS' if g1 else 'FAIL'}  (med {st['med']:+.1f} vs null95 med "
                                      f"{float(np.median(null95)):+.1f}; Q1 {st['q1']:+.1f}; rel 0050 {int((rel>0).sum())}/4)")
        print(f"H={H} done {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False, float_format="%.3f")
    print("\n=== GATE (main cell k=10 H=20, sticky + slippage, 58.5 bps) ===")
    for line in gate_lines:
        print("  " + line)
    print("\n=== P-TSM-01: sticky+slip median vs G0 full-rotation fold median (mom20 +37.9 / mom60 +29.6) ===")
    for name, g0 in (("mom20", 37.9), ("mom60", 29.6)):
        r = df[(df.carrier == name) & df.main].iloc[0]
        print(f"  {name}: G0 {g0:+.1f} -> full-rot(PURGE41) {r.full58_med:+.1f} -> sticky {r.sticky58_med:+.1f} -> "
              f"sticky+slip {r.ss58_med:+.1f}  (change vs G0 {100*(r.ss58_med/g0-1):+.0f}%)  > null95 {r.null95_med:+.1f}: "
              f"{'yes' if r.ss58_med > r.null95_med else 'no'}")
    print("\n=== P-TSM-02: fold-1 (2022 bear) excess over 0050 > +20 pp on both carriers ===")
    for name in CARRIERS:
        r = df[(df.carrier == name) & df.main].iloc[0]
        print(f"  {name}: f1 net {r.ss58_f1:+.1f} vs 0050 {r.ss58_f1 - r.rel_f1:+.1f} -> rel {r.rel_f1:+.1f} pp "
              f"{'PASS' if r.rel_f1 > 20 else 'FAIL'}")


if __name__ == "__main__":
    main()
