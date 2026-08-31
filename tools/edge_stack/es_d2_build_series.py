"""edge_stack D2 — 第四口井 W4（cross_asset_equity equity sleeve）序列重建 + 對帳
（spec: autoresearch/edge_stack/PROMPT_edge_stack.md §6，P-ES-5..8 凍結）。

W4 載體（凍結參數逐字重放，零新選擇、零新 frozen 讀取）：
  W4  主載體 : equity sleeve — EQUITY_POS 20 檔等權 basket、TSMOM L=250/H=20、long_short、
              net@5bps（cae_004 中點；2/10bps 敏感度另報）——逐字複用
              tools/universal_probe/equity_g4.basket()。
              序列性質：因果 walk-forward，**非 frozen held-out**（L=250 由 G1 全歷史選出，
              closure 誠實邊界 #3）；Sharpe 級讀數須帶 selection caveat。
  W4′ 補充   : 2-basket walk-forward vol-parity（crypto9 日線 L=250 net@2bps + equity sleeve）
              ——逐字複用 equity_g4.wf_vol_parity()。與 W1 機制性同源（crypto sleeve），
              僅供量化同源膨脹，不入獨立性裁決。

對帳紀律（spec §6.1）：重建與 cae_004_cost_walkforward.tsv 記載值誤差 <10% 才進讀數；
對不上 → W4 剔出（spec §6.4），不改參數硬湊。

輸出：
  autoresearch/edge_stack/reports/es_d2_series_w4.tsv    (date, ret)  equity sleeve @5bps
  autoresearch/edge_stack/reports/es_d2_series_w4p.tsv   (date, ret)  2-basket vp_WF @equity 5bps
  autoresearch/edge_stack/reports/_es_d2_recon.tsv       對帳表
  autoresearch/edge_stack/reports/_es_d2_w4_freq.tsv     W4 頻率原始讀數（analyze 彙整）
執行：uv run python tools/edge_stack/es_d2_build_series.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.equity_g3 import EQUITY_POS                 # noqa: E402
from tools.universal_probe.equity_g4 import basket, sharpe, wf_vol_parity  # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close     # noqa: E402

REP = ROOT / "autoresearch" / "edge_stack" / "reports"

L, H = 250, 20
EC_MAIN = 5.0
FREQ_WINDOW_START = pd.Timestamp("2024-01-01")  # W1/W2 同代窗（頻率帳口徑）

# 對帳基準（cae_004_cost_walkforward.tsv 記載，literal；L=250 三個 equity cost 列）
CAE004_L250 = {
    2.0: {"crypto_sharpe": 0.410, "equity_sharpe": 0.830, "vp_walkfwd_sharpe": 0.889},
    5.0: {"crypto_sharpe": 0.410, "equity_sharpe": 0.827, "vp_walkfwd_sharpe": 0.887},
    10.0: {"crypto_sharpe": 0.410, "equity_sharpe": 0.822, "vp_walkfwd_sharpe": 0.884},
}

recon_rows = []


def _recon(metric, rebuilt, recorded, tol_pct=10.0):
    err = abs(rebuilt - recorded) / abs(recorded) * 100 if recorded != 0 else abs(rebuilt)
    ok = err < tol_pct
    recon_rows.append({"metric": metric, "rebuilt": round(rebuilt, 4),
                       "recorded": recorded, "err_pct": round(err, 3), "pass": bool(ok)})
    print(f"  {metric:34s} rebuilt={rebuilt:+.4f} recorded={recorded:+.4f} "
          f"err={err:.2f}% {'PASS' if ok else 'FAIL'}")
    return ok


def w4_freq() -> dict:
    """W4 頻率帳（2024-01-01+ 同代窗）：sign 翻轉腿數 / basket rebalance 事件日。"""
    n_flip = 0
    reb_days: set = set()
    span_weeks = None
    for s in EQUITY_POS:
        close = load_close(s, "1day")
        arr = close.to_numpy()
        reb = np.arange(L, len(arr), H)
        sig = np.sign(arr[reb] - arr[reb - L])
        prev = np.concatenate([[0.0], sig[:-1]])
        ts = close.index[reb]
        m = np.asarray(ts >= FREQ_WINDOW_START)
        n_flip += int((sig[m] != prev[m]).sum())
        reb_days.update(ts[m].normalize())
        w = (ts[m][-1] - ts[m][0]).days / 7.0
        span_weeks = max(span_weeks or 0.0, w)
    return {"w4_signflip_orders_per_week": n_flip / span_weeks,
            "w4_rebalance_event_days_per_week": len(reb_days) / span_weeks,
            "w4_window_weeks": span_weeks}


def main():
    REP.mkdir(parents=True, exist_ok=True)
    print(f"=== W4 equity sleeve — equity_g4.basket(EQUITY_POS, {L}, {H}) 逐字重放 ===")
    cr = basket(UNIVERSE9, L, H, 2.0)
    ok = True
    eq_main = None
    for ec in (2.0, 5.0, 10.0):
        eq = basket(EQUITY_POS, L, H, ec)
        j = pd.concat({"c": cr, "e": eq}, axis=1).dropna()
        se, sc = sharpe(j["e"]), sharpe(j["c"])
        comb_wf, wc_mean = wf_vol_parity(cr, eq)
        vp = sharpe(comb_wf)
        rec = CAE004_L250[ec]
        ok &= _recon(f"ec{ec:g}_equity_sharpe", se, rec["equity_sharpe"])
        ok &= _recon(f"ec{ec:g}_vp_walkfwd_sharpe", vp, rec["vp_walkfwd_sharpe"])
        if ec == 2.0:
            ok &= _recon("crypto_sharpe(共通)", sc, rec["crypto_sharpe"])
        if ec == EC_MAIN:
            eq_main, comb_main = eq, comb_wf

    for name, s in [("w4", eq_main), ("w4p", comb_main)]:
        out = REP / f"es_d2_series_{name}.tsv"
        pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "ret": s.values}).to_csv(
            out, sep="\t", index=False)
        print(f"wrote {out.name}: {len(s)} days [{s.index[0].date()} → {s.index[-1].date()}]")

    fr = w4_freq()
    pd.DataFrame([{"metric": k, "value": round(float(v), 3)} for k, v in fr.items()]).to_csv(
        REP / "_es_d2_w4_freq.tsv", sep="\t", index=False)
    print(f"freq(2024+): {fr}")

    pd.DataFrame(recon_rows).to_csv(REP / "_es_d2_recon.tsv", sep="\t", index=False)
    print(f"\nreconciliation: W4={'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
