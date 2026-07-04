"""T003 — analytic economic bound for the TW 1min vol-targeting increment.

No new training. Reads the measured forecast-quality increments from
as_002b_increment_tod.json (seasonality-adjusted kill gate) and the target
dispersion from as_001_targets.json, and computes a Moreira-Muir-style upper
bound on the Sharpe gain of a vol-targeting overlay driven by the FEATURE
INCREMENT (stacked vs baseline-only), against a lower bound on the incremental
transaction cost. Every free parameter is set GENEROUSLY toward GO; if the
bound is still <= 0 the pre-registered H4 kill fires (no backtest, no frozen).

Model (stated in reports/as_003.md):
  x = log sigma ~ N(m, s^2); forecast captures R^2 of var(x); w ∝ 1/sigma_hat^2
  under constant conditional mean (the MOST favorable case for vol timing):
      SR_multiplier(R^2) = exp(2 s^2 R^2)
  Incremental gross Sharpe  = S_carrier * [M(R2_stacked) - M(R2_base)]
  Incremental gross return  = that * vol_target
  Turnover lower bound: the incremental forecast component f has var
  ΔR^2 s^2 and, as AR(1) with per-rebalance persistence phi, innovates
      E|Δw|/w = 2 * sqrt(2(1-phi)) * sqrt(ΔR^2) * s * sqrt(2/pi)
  per rebalance; annual incremental cost = turnover/day * 250 * cost_oneway.

Caveats making this an UPPER bound on gain: pooled R^2 (includes cross-symbol
level, not all usable for timing), constant-mu assumption, S_carrier and s at
the generous end.

    uv run python tools/feature_diagnostics/dist_stable/act_sizing_bound.py \
        --out autoresearch/feature_diag/tw_1min_actsizing/as_003_bound.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

SQRT_2_PI = math.sqrt(2.0 / math.pi)


def sr_multiplier(r2: float, s: float) -> float:
    return math.exp(2.0 * s * s * r2)


def turnover_per_reb(delta_r2: float, s: float, phi: float) -> float:
    """E|Δw|/w per rebalance for the incremental forecast component."""
    innov = math.sqrt(2.0 * (1.0 - phi)) * math.sqrt(delta_r2) * s
    return 2.0 * innov * SQRT_2_PI


def scenario(name, r2_base, delta_r2, s, s_carrier, vol_target,
             phi, reb_per_day, cost_oneway, days=250):
    m0 = sr_multiplier(r2_base, s)
    m1 = sr_multiplier(r2_base + delta_r2, s)
    d_sr = s_carrier * (m1 - m0)
    gain_ret = d_sr * vol_target
    tau_day = turnover_per_reb(delta_r2, s, phi) * reb_per_day
    cost_ret = tau_day * days * cost_oneway
    return {
        "scenario": name, "r2_base": r2_base, "delta_r2": delta_r2,
        "s_logvol": s, "sharpe_carrier": s_carrier, "vol_target": vol_target,
        "phi_per_reb": phi, "reb_per_day": reb_per_day,
        "cost_oneway": cost_oneway,
        "sr_mult_base": round(m0, 4), "sr_mult_stacked": round(m1, 4),
        "delta_sharpe_gross": round(d_sr, 4),
        "gain_ret_annual": round(gain_ret, 5),
        "turnover_oneway_per_day": round(tau_day, 4),
        "cost_ret_annual": round(cost_ret, 5),
        "net_ret_annual": round(gain_ret - cost_ret, 5),
        "cost_over_gain": round(cost_ret / gain_ret, 1) if gain_ret > 0
        else float("inf"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc-json", default=os.path.join(
        "autoresearch", "feature_diag", "tw_1min_actsizing",
        "as_002b_increment_tod.json"))
    ap.add_argument("--targets-json", default=os.path.join(
        "autoresearch", "feature_diag", "tw_1min_actsizing",
        "as_001_targets.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.inc_json) as fh:
        inc = json.load(fh)["results"]
    with open(args.targets_json) as fh:
        tgt = json.load(fh)["targets"]

    # measured inputs (take the BEST arm — generous)
    def best_delta(target):
        arms = inc[target]["arms"]
        return max(a["delta_r2"] for a in arms.values())

    rv60_r20 = inc["rv60"]["m0"]["r2"]
    rv60_d = best_delta("rv60")                      # ~ +0.067
    rvn_r20 = inc["rvnext"]["m0"]["r2"]
    rvn_d = best_delta("rvnext")                     # ~ +0.007
    s_rv60 = tgt["rv60"]["drift"]["std_late"]        # pooled -> generous
    s_rvn = tgt["rvnext"]["drift"]["std_late"]

    rows = []
    # ── bar-level path: exploit rv60 increment, rebalance ~hourly ──
    for phi, tag in ((0.80, "phi.80"), (0.95, "phi.95_generous")):
        for s_car in (0.7, 1.0):
            rows.append(scenario(
                f"bar60|{tag}|Scarrier{s_car}", rv60_r20, rv60_d, s_rv60,
                s_car, 0.20, phi, reb_per_day=4.5, cost_oneway=0.003))
    # ── session-level path: rvnext increment, rebalance daily ──
    for phi, tag in ((0.90, "phi.90"), (0.99, "phi.99_generous")):
        for s_car in (0.7, 1.0):
            rows.append(scenario(
                f"session|{tag}|Scarrier{s_car}", rvn_r20, rvn_d, s_rvn,
                s_car, 0.20, phi, reb_per_day=1.0, cost_oneway=0.003))
    # ── escape-hatch probe: index-futures execution (out of scope: forecast
    # is per-symbol; idiosyncratic activity may cancel at index level) ──
    for s_car in (0.7, 1.0):
        rows.append(scenario(
            f"session_futures_OOS-scope|phi.99|Scarrier{s_car}", rvn_r20,
            rvn_d, s_rvn, s_car, 0.20, 0.99, reb_per_day=1.0,
            cost_oneway=0.0003))

    hdr = (f"{'scenario':44s} {'ΔSR':>7s} {'gain%/y':>8s} "
           f"{'τ/day':>7s} {'cost%/y':>8s} {'net%/y':>8s} {'c/g':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['scenario']:44s} {r['delta_sharpe_gross']:7.4f} "
              f"{100*r['gain_ret_annual']:8.3f} "
              f"{r['turnover_oneway_per_day']:7.4f} "
              f"{100*r['cost_ret_annual']:8.3f} "
              f"{100*r['net_ret_annual']:8.3f} {r['cost_over_gain']:6.1f}")

    stock_rows = [r for r in rows if "futures" not in r["scenario"]]
    verdict = ("NoGo: all stock-execution scenarios net<=0"
               if all(r["net_ret_annual"] <= 0 for r in stock_rows)
               else "check: some stock scenario net>0")
    out = {
        "inputs": {
            "rv60": {"r2_base": rv60_r20, "delta_r2_best": rv60_d,
                     "s_logvol_pooled": s_rv60},
            "rvnext": {"r2_base": rvn_r20, "delta_r2_best": rvn_d,
                       "s_logvol_pooled": s_rvn},
            "cost_oneway_stock": 0.003, "cost_oneway_futures": 0.0003,
        },
        "scenarios": rows,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n{verdict}\n-> {args.out}")


if __name__ == "__main__":
    main()
