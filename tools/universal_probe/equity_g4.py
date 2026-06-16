"""cross_asset_equity Phase 4 — 真實成本校準 + walk-forward vol-parity（G3 增益可實作性）。

驗兩件事：
  1. 真實股票成本（per-side commission+spread）下，equity-basket edge 是否存活。
     equity 日線慢速 turnover ~2.6/yr、breakeven ~300bps → 預期成本不致命，但須校。
  2. G3 的 vol-parity 增益是否**可實作**（用滾動 trailing vol 定權、非全期 in-sample）。

協定：
  - 慢速載體 L=120/H=20 與 L=250/H=20。
  - 成本 per-class per-side：crypto 2bps（既定 maker）；equity 掃 {2,5,10} bps（commission+spread）。
  - basket = 類別內等權 net 日報酬。
  - walk-forward vol-parity：w_t ∝ 1/σ_{trailing,t-1}（252 日 rolling，shift 1 防 look-ahead），
    crypto vs equity 兩 sleeve 配權，重組合報酬。
  - 對照：equal-weight 2-sleeve、in-sample vol-parity（G3 上界）、crypto-only。

執行：uv run python tools/universal_probe/equity_g4.py
輸出：autoresearch/cross_asset_equity/cae_004_cost_walkforward.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.universal_probe.equity_g3 import EQUITY_POS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
BARS_PER_YEAR = 252


def strat_net(close: pd.Series, l: int, h: int, cost_bps: float) -> pd.Series:
    arr = close.to_numpy()
    n = len(arr)
    if n <= l + h:
        return pd.Series(dtype=float)
    pos = np.full(n, np.nan)
    reb = np.arange(l, n, h)
    sig = np.sign(arr[reb] - arr[reb - l])
    for i, t in enumerate(reb):
        pos[t:min(t + h, n)] = sig[i]
    ret = np.empty(n); ret[0] = 0.0; ret[1:] = arr[1:] / arr[:-1] - 1.0
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turn = np.zeros(n)
    prev = np.concatenate([[0.0], sig[:-1]])
    turn[reb] = np.abs(sig - prev)
    net = pos_prev * ret - turn * cost_bps / 1e4
    return pd.Series(net, index=close.index).dropna()


def basket(syms, l, h, cost_bps):
    d = pd.DataFrame({s: strat_net(load_close(s, "1day"), l, h, cost_bps) for s in syms})
    return d.mean(axis=1, skipna=True).dropna()


def sharpe(x):
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else np.nan


def ann(x):
    return float(x.mean() * BARS_PER_YEAR * 100)


def wf_vol_parity(c: pd.Series, e: pd.Series):
    """walk-forward inverse-vol：w ∝ 1/σ_{trailing 252d, shift 1}。"""
    j = pd.concat({"c": c, "e": e}, axis=1).dropna()
    vc = j["c"].rolling(252, min_periods=60).std().shift(1)
    ve = j["e"].rolling(252, min_periods=60).std().shift(1)
    wc = (1 / vc) / (1 / vc + 1 / ve)
    we = 1 - wc
    comb = (wc * j["c"] + we * j["e"]).dropna()
    return comb, float(wc.dropna().mean())


def main() -> None:
    rows = []
    for l, h in [(120, 20), (250, 20)]:
        cr = basket(UNIVERSE9, l, h, 2.0)
        for ec in (2.0, 5.0, 10.0):
            eq = basket(EQUITY_POS, l, h, ec)
            j = pd.concat({"c": cr, "e": eq}, axis=1).dropna()
            cc, ee = j["c"], j["e"]
            Sc, Se = sharpe(cc), sharpe(ee)
            eqw = sharpe((cc + ee) / 2)
            # in-sample vol-parity (G3 上界)
            wci = (1 / cc.std()) / (1 / cc.std() + 1 / ee.std())
            vp_is = sharpe(wci * cc + (1 - wci) * ee)
            # walk-forward vol-parity
            comb_wf, wc_mean = wf_vol_parity(cr, eq)
            vp_wf = sharpe(comb_wf)
            rows.append({
                "L": l, "H": h, "equity_cost_bps": ec,
                "crypto_sharpe": round(Sc, 3), "equity_sharpe": round(Se, 3),
                "equity_ann_pct": round(ann(ee), 1),
                "eqw_sharpe": round(eqw, 3),
                "vp_insample_sharpe": round(vp_is, 3),
                "vp_walkfwd_sharpe": round(vp_wf, 3),
                "wf_wc_mean": round(wc_mean, 2),
            })
            print(f"L={l} H={h} eqcost={ec:>4.1f}bps | crypto S={Sc:.3f} equity S={Se:.3f} "
                  f"(ann {ann(ee):+.1f}%) | eqw={eqw:.3f} vp_IS={vp_is:.3f} "
                  f"**vp_WF={vp_wf:.3f}** (wc̄={wc_mean:.2f})")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cae_004_cost_walkforward.tsv", sep="\t", index=False)
    print("\n判讀：vp_WF（可實作）≥ crypto-only 且 equity edge 在 10bps 成本下仍正 → G3 增益穩健可實作。")


if __name__ == "__main__":
    main()
