"""s6_maker1 P1/P2 — S6 rule arms (10) x execution models {T, Mfb15, Mfb60, Mcx15, Mcx60}; BTC main, U9 extension for arms with BTC Sharpe > 0
under any maker model. Writes reports/s6m_p1_replay.md, s6m_p1_cells.tsv"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.s6m_engine import load_1min, tf_bars, rule_pos, simulate, RULES, REP, MAIN_START, DEV_END, sharpe   # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9                                                                # noqa: E402

MODELS = [("T", 0), ("Mfb", 15), ("Mfb", 60), ("Mcx", 15), ("Mcx", 60)]
FAMILY = {"kline": "REVERSAL", "sr": None, "donch": "BREAKOUT", "zz": "TREND", "dtb": "BREAKOUT"}


def fam_of(card, variant):
    if card == "sr":
        return "REVERSAL" if variant == "bounce" else "BREAKOUT"
    return FAMILY[card]


def run_symbol(sym: str, t0: float):
    p = load_1min(sym)
    m = p["m"]; keep = (m >= int(pd.Timestamp("2019-10-01").timestamp() // 60)) & (m < int(DEV_END.timestamp() // 60))   # warm-up before 2020 for 15-min rules
    p = {k: v[keep] for k, v in p.items()}
    bars = tf_bars(p)
    out = []
    for card, variant in RULES:
        pos = rule_pos(bars, card, variant)
        for model, tau in MODELS:
            daily, st = simulate(p, bars, pos, model, tau)
            d = daily[daily.index >= MAIN_START]
            yr = d.groupby(d.index.year).mean() * 365 * 100
            out.append(dict(sym=sym, family=fam_of(card, variant), arm=f"{card}_{variant}", model=f"{model}{tau if tau else ''}", sharpe=sharpe(d),
                            ann_pct=float(d.mean() * 365 * 100), years_pos=int((yr > 0).sum()), n_years=len(yr), yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()), **st))
            print(f"{sym} {card}_{variant:9s} {model}{tau:<3d} Sharpe {out[-1]['sharpe']:+.2f} ann {out[-1]['ann_pct']:+.1f}% legs {st['n_legs']} fill {st['fill_rate'] if st['fill_rate']==st['fill_rate'] else float('nan'):.2f} adv {st['adverse_bps'] if st['adverse_bps']==st['adverse_bps'] else float('nan'):+.1f}bps [{time.time()-t0:.0f}s]", flush=True)
    return out


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True)
    rows = run_symbol("BTCUSDT", t0)
    B = pd.DataFrame(rows)
    cand = sorted(set(B[(B.model != "T") & (B.sharpe > 0)].arm))
    ext = []
    for sym in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
        if not cand:
            break
        r = run_symbol(sym, t0); ext += [x for x in r if x["arm"] in cand]
    D = pd.concat([B, pd.DataFrame(ext)], ignore_index=True) if ext else B
    D.to_csv(REP / "s6m_p1_cells.tsv", sep="\t", index=False, float_format="%.4f")
    # gate per arm: Mfb and Mcx (any tau) BTC Sharpe > 0.5 & years >= 4/5 & U9 symbols with Sharpe > 0 >= 6/9 (using the same model)
    g = []
    for arm in sorted(set(B.arm)):
        for tau in (15, 60):
            fb = B[(B.arm == arm) & (B.model == f"Mfb{tau}")].iloc[0]; cx = B[(B.arm == arm) & (B.model == f"Mcx{tau}")].iloc[0]
            u9 = D[(D.arm == arm) & (D.model == f"Mfb{tau}")]
            g.append(dict(arm=arm, tau=tau, btc_T=float(B[(B.arm == arm) & (B.model == "T")].iloc[0].sharpe), btc_Mfb=fb.sharpe, btc_Mcx=cx.sharpe,
                          years_fb=int(fb.years_pos), fill_fb=fb.fill_rate, adverse_fb=fb.adverse_bps, syms_pos=int((u9.sharpe > 0).sum()), n_syms=len(u9),
                          gate=bool(fb.sharpe > 0.5 and cx.sharpe > 0.5 and fb.years_pos >= 4 and (u9.sharpe > 0).sum() >= 6)))
    G = pd.DataFrame(g); G.to_csv(REP / "s6m_p1_gate.tsv", sep="\t", index=False, float_format="%.4f")
    def md(df, nd=2):
        cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join((f"{v:.{nd}f}" if isinstance(v, float) else str(v)) for v in r.tolist()) + " |")
        return "\n".join(out)
    L = ["# s6_maker1 P1 — S6 規則臂 × 執行模型（BTC 15min；1-min 成交模擬；零訓練）", "",
         "模型：T = 次分鐘市價 7 bps；Mfb(τ) = 訊號收盤價掛限價、τ 分鐘內穿越即以 c0 成交 2 bps、否則第 τ 分鐘市價 7 bps；Mcx(τ) = 未成交進場取消（出場一律 Mfb）。"
         "`fill_rate` = 被動成交比例；`adverse_bps` = 被動成交分鐘收盤相對 c0 的順向（+）/逆向（−）均值；統計窗 2020-01→2024-12。", "",
         f"- 過 gate（Mfb ∧ Mcx Sharpe > 0.5 ∧ 年 ≥ 4/5 ∧ U9 延伸幣 ≥ 6/9）：**{int(G.gate.sum())}/{len(G)}**", "",
         "## BTC 全表", "", md(B[["family", "arm", "model", "sharpe", "ann_pct", "years_pos", "n_years", "n_legs", "fill_rate", "adverse_bps", "eff_cost_bps"]]), "",
         "## gate 表（含 U9 延伸）", "", md(G), ""]
    if ext:
        E = pd.DataFrame(ext); L += ["## U9 延伸（BTC 上任一 maker 模型 Sharpe > 0 的臂）", "", md(E[["sym", "arm", "model", "sharpe", "ann_pct", "years_pos", "fill_rate", "adverse_bps"]]), ""]
    (REP / "s6m_p1_replay.md").write_text("\n".join(L))
    print(f"gate {int(G.gate.sum())}/{len(G)}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
