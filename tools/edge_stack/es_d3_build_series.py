"""edge_stack D3 — W3new（R-CT01 2022+ 窗）序列重建 + 對帳
（spec: autoresearch/edge_stack/PROMPT_edge_stack.md §7，P-ES-9..12 凍結，commit 4e04fed）。

紀律（spec §7.1）：**零新 frozen 讀取**——消費 2026-07-29 frozen test（L-FT01）已留存的
逐 trade tape `autoresearch/btcusdt_1min_frozen_test/results_ft_trades.tsv`（已記名消費窗
2022-01-01→2025-05-01），與 D1 消費 results_e3_m1m4.tsv 同紀律。不重跑 tape、不動未消費資料。

W3new 主載體 = R-CT01 × mk2；日聚合口徑同 D1 W3 主口徑：每 trade 等名目 1 單位，
日報酬 = Σ net_bps/1e4（by entry_date）。敏感度 W3b = R-DC01 × mk2（僅記錄不入裁決）。

對帳（spec §7.2；錨點口徑釐清如實記載）：spec 原列 ev_med/ev_mean 為錨，但 report.md
「誠實邊界」#3 明載 ev_* 為**全叢集事件層**統計（n_events=5,410），而 trades tsv 只含
非重疊執行 trades（n_trades=2,577）——母體不同本就不可比（首跑 FAIL 即此因，非數值錯誤）。
改用同母體（trade 層）記載錨：per-period n_trades（exact）+ win_rate + pf + FULL final_equity，
<10% 才進讀數；對不上 → W3new 剔出（spec §7.5），不改口徑硬湊。

輸出：
  autoresearch/edge_stack/reports/es_d3_series_w3new.tsv   (date, ret)
  autoresearch/edge_stack/reports/_es_d3_w3b.tsv           敏感度序列（R-DC01 mk2）
  autoresearch/edge_stack/reports/_es_d3_recon.tsv         對帳表
執行：uv run python tools/edge_stack/es_d3_build_series.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "autoresearch" / "btcusdt_1min_frozen_test"
REP = ROOT / "autoresearch" / "edge_stack" / "reports"

recon_rows = []


def _recon(metric, rebuilt, recorded, tol_pct=10.0):
    err = abs(rebuilt - recorded) / abs(recorded) * 100 if recorded != 0 else abs(rebuilt)
    ok = err < tol_pct
    recon_rows.append({"metric": metric, "rebuilt": round(float(rebuilt), 4),
                       "recorded": recorded, "err_pct": round(float(err), 3), "pass": bool(ok)})
    print(f"  {metric:28s} rebuilt={rebuilt:+.4f} recorded={recorded:+.4f} "
          f"err={err:.2f}% {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    REP.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(FT / "results_ft_trades.tsv", sep="\t", parse_dates=["entry_date"])
    rec = pd.read_csv(FT / "results_ft.tsv", sep="\t")

    print("=== W3new — R-CT01 mk2 逐 trade tape 消費（零新讀取）===")
    ok = True
    for carrier, tag in [("R-CT01", "w3new"), ("R-DC01", "w3b")]:
        g = tr[(tr.carrier == carrier) & (tr.cost == "mk2")]
        if carrier == "R-CT01":
            for period in ("FULL", "2022", "2023", "2024", "2025"):
                sub = g if period == "FULL" else g[g.entry_date.dt.year == int(period)]
                row = rec[(rec.carrier == carrier) & (rec.cost == "mk2") & (rec.period == period)].iloc[0]
                ok &= _recon(f"{period}_n_trades", float(len(sub)), float(row["n_trades"]), tol_pct=0.01)
                ok &= _recon(f"{period}_win_rate", float((sub.net_bps > 0).mean()), float(row["win_rate"]))
                pos, neg = sub.net_bps[sub.net_bps > 0].sum(), sub.net_bps[sub.net_bps < 0].sum()
                ok &= _recon(f"{period}_pf", float(pos / abs(neg)), float(row["pf"]))
            row_full = rec[(rec.carrier == carrier) & (rec.cost == "mk2") & (rec.period == "FULL")].iloc[0]
            ok &= _recon("FULL_final_equity", float(g.sort_values("entry_row").equity_after.iloc[-1]),
                         float(row_full["final_equity"]))
        daily = g.groupby(g.entry_date.dt.normalize())["net_bps"].sum() / 1e4
        daily.index.name = "date"
        out = REP / ("es_d3_series_w3new.tsv" if tag == "w3new" else "_es_d3_w3b.tsv")
        pd.DataFrame({"date": daily.index.strftime("%Y-%m-%d"), "ret": daily.values}).to_csv(
            out, sep="\t", index=False)
        wk = (daily.index[-1] - daily.index[0]).days / 7.0
        print(f"wrote {out.name}: {len(daily)} trade-days "
              f"[{daily.index[0].date()} → {daily.index[-1].date()}]; "
              f"trades/week={len(g)/wk:.2f}")

    pd.DataFrame(recon_rows).to_csv(REP / "_es_d3_recon.tsv", sep="\t", index=False)
    print(f"\nreconciliation: W3new={'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
