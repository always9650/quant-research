"""well_cap1 S0 — Track S audit: liquidity proxy, the frozen-window trap, and the wiring.

spec: autoresearch/well_cap1/PROMPT_well_cap1.md, Track S S0.  Zero training, zero RL,
zero alpha claim, dev only.

  (a) 4h dollar-volume panel DV = Volume x Close over U9, **cut at SEG_DEV_END = 2024-12-11
      on load** (the raw npy runs to 2026-06-11, i.e. past the frozen boundary -- the cut is
      the first thing load_dv does, and this report states it).
  (b) proxy validation on the bookDepth overlap window (2023-01-01 .. 2024-12-11):
      per (sym, 4h bar) Spearman rho(log DV, log N1), pooled and within-symbol; plus the
      cross-symbol Kendall tau between the DV ordering and the N1 ordering.
      **Pre-registered gate: within-symbol rho >= 0.5 AND cross-symbol tau >= 0.7**
      -> the proxy may be extrapolated to the full dev window; otherwise S1/S2 are run on
      2023-01+ only and the sample limit is stated at the head of every report.
      Disclosure (spec P-C-1): the cross-symbol half was already spot-checked at 0.889 while
      planning this campaign, so only the within-symbol half is a live prediction.
  (c) wiring: W1 segment turnover x ws1_common.slip_bps assert, and the alignment statistics
      of the three grids (1-min bars / 4h decision bars / hourly bookDepth).

Run:  uv run python tools/well_gen/wz1_s0_audit.py
Out:  autoresearch/well_cap1/reports/wc1x_s0_audit.md (+ wc1x_s0_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import (REP, md, write_tsv, load_dv, bookdepth_4h,   # noqa: E402
                                       impact_bps, FOLD_CUTS, BD_START)
from tools.well_gen.ws1_common import SEG_DEV_END, load_segments, w1_positions       # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, DATA_DIR                     # noqa: E402

GATE_RHO, GATE_TAU = 0.5, 0.7
CLIP_REF = 1e6                     # $1M reference clip (ws1 P1 convention)


def part_a(out):
    raw_max = {}
    for s in UNIVERSE9:
        a = np.load(DATA_DIR / f"{s}_4hour.npy")
        raw_max[s] = pd.to_datetime(a[:, 0], unit="s").max()
    dv = load_dv()
    rows = []
    for s, g in dv.groupby("sym"):
        rows.append(dict(sym=s, n_bars=len(g), start=g.ts.min(), end=g.ts.max(),
                         raw_end=raw_max[s], dv_med_musd=float(g.dv.median() / 1e6),
                         vol_nan=int(g.vol_base.isna().sum())))
    df = pd.DataFrame(rows).sort_values("dv_med_musd", ascending=False)
    write_tsv(df, REP / "wc1x_s0_dv_panel.tsv")
    cut_ok = bool((df.end < SEG_DEV_END).all()) and bool((df.raw_end > SEG_DEV_END).all())
    out.append("## (a) 流動性代理面板 ＋ frozen 陷阱\n\n" + md(df, 1) + "\n\n"
               f"**陷阱已處理**：raw npy 全 9 幣延伸到 {max(raw_max.values()).date()}（跨過 frozen "
               f"邊界），`load_dv()` 載入後**第一件事**即切 `ts < SEG_DEV_END = "
               f"{SEG_DEV_END.date()}`；切後最大 ts = {df.end.max()} → "
               f"**{'PASS' if cut_ok else 'FAIL'}**。DV = Volume × Close（第 5 欄為幣本位量），"
               f"vol_nan 合計 {int(df.vol_nan.sum())}。\n")
    return dv, cut_ok


def part_b(out, dv):
    bd = bookdepth_4h()
    m = dv.merge(bd[["sym", "ts", "n1", "n5"]], on=["sym", "ts"], how="inner")
    m = m[(m.ts >= BD_START) & (m.dv > 0) & (m.n1 > 0)].copy()
    m["ldv"], m["ln1"] = np.log(m.dv), np.log(m.n1)
    rows = []
    for s, g in m.groupby("sym"):
        rho = spearmanr(g.ldv, g.ln1).statistic
        rows.append(dict(sym=s, n_bars=len(g), rho_within=float(rho),
                         dv_med_musd=float(g.dv.median() / 1e6),
                         n1_med_musd=float(g.n1.median() / 1e6),
                         slip1m_bps=float(np.median(impact_bps(CLIP_REF, g.n1, g.n5)))))
    w = pd.DataFrame(rows).sort_values("dv_med_musd", ascending=False)
    write_tsv(w, REP / "wc1x_s0_proxy_within.tsv")
    rho_pooled = float(spearmanr(m.ldv, m.ln1).statistic)
    rho_med = float(w.rho_within.median())
    tau = float(kendalltau(w.dv_med_musd.rank(), w.n1_med_musd.rank()).statistic)
    ok_rho, ok_tau = rho_med >= GATE_RHO, tau >= GATE_TAU
    out.append("## (b) 代理驗證（bookDepth 重疊窗 2023-01-01 → 2024-12-11）\n\n" + md(w, 3) + "\n\n"
               f"- **within-symbol** ρ(log DV, log N1) 逐幣中位 = **{rho_med:.3f}**"
               f"（範圍 {w.rho_within.min():.3f} – {w.rho_within.max():.3f}）"
               f"、pooled = {rho_pooled:.3f}；gate ≥ {GATE_RHO} → "
               f"**{'PASS' if ok_rho else 'FAIL'}**\n"
               f"- **cross-symbol** Kendall τ（DV 排序 vs N1 排序，9 幣）= **{tau:.3f}**；"
               f"gate ≥ {GATE_TAU} → **{'PASS' if ok_tau else 'FAIL'}**"
               f"　*（規劃時已抽查 0.889，本半邊非預測——P-C-1 揭露）*\n"
               f"- 合計 → **{'代理可外推至全 dev' if (ok_rho and ok_tau) else 'S1/S2 限 2023-01+，報告頭須寫明樣本限制'}**\n")
    return m, (ok_rho and ok_tau), dict(rho_within_med=rho_med, rho_pooled=rho_pooled, tau=tau)


def part_c(out, dv):
    d = load_segments()
    pos, turn, net = w1_positions(d)
    d = d.assign(pos=pos, turn=turn, net=net)
    bd = bookdepth_4h()
    # W1 decides at ts, executes over the following 4h bar -> join the book at the decision bar
    j = d.merge(bd[["sym", "ts", "n1", "n5"]], on=["sym", "ts"], how="left")
    ov = j[(j.ts >= BD_START) & (j.ts < SEG_DEV_END)]
    cov = float(ov.n1.notna().mean())
    # wiring assert: impact is monotone in clip (where both reads are inside the +-5 % book)
    # and finite at the reference clip.  slip_bps returns NaN once the clip exhausts the +-5 %
    # band -- that is the ws1 instrument boundary, not a defect, so the monotonicity test is
    # restricted to finite pairs and the exhaustion rate is reported separately (S1 needs it).
    sub = ov[ov.n1.notna()]
    n1a, n5a = sub.n1.to_numpy(), sub.n5.to_numpy()
    imp = impact_bps(CLIP_REF, n1a, n5a)
    grid = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8]
    curves = {q: impact_bps(q, n1a, n5a) for q in grid}
    mono = True
    for q_lo, q_hi in zip(grid[:-1], grid[1:]):
        a, b = curves[q_lo], curves[q_hi]
        f = np.isfinite(a) & np.isfinite(b)
        mono &= bool(np.all(b[f] >= a[f] - 1e-12))
    fin = float(np.isfinite(imp).mean())
    exh = pd.DataFrame([dict(clip_usd=q, exhaust_pct=100.0 * float(np.isnan(curves[q]).mean()),
                             impact_med_bps=float(np.nanmedian(curves[q]))) for q in grid])
    write_tsv(exh, REP / "wc1x_s0_exhaust.tsv")
    rows = []
    for s, g in ov[ov.n1.notna()].groupby("sym"):
        i = impact_bps(CLIP_REF, g.n1.to_numpy(), g.n5.to_numpy())
        rows.append(dict(sym=s, n_seg=len(g), turn_mean=float(g.turn.mean()),
                         slip1m_med_bps=float(np.nanmedian(i)),
                         cost_at_1m_bps=float(np.nanmedian(i) * g.turn.mean())))
    w = pd.DataFrame(rows).sort_values("slip1m_med_bps")
    write_tsv(w, REP / "wc1x_s0_wiring.tsv")

    # grid alignment statistics
    gap = dv.sort_values(["sym", "ts"]).groupby("sym").ts.diff().dt.total_seconds() / 3600.0
    seg_off = (d.ts.dt.hour % 4).value_counts().to_dict()
    bdh = bookdepth_4h(); n_h = bdh.n_hours.value_counts().to_dict()
    align = pd.DataFrame([
        dict(grid="4h DV npy", n_rows=len(dv), note=f"bar 間距 4h 佔 {float((gap == 4).mean()):.4f}；"
             f"最大缺口 {float(np.nanmax(gap)):.0f}h"),
        dict(grid="W1 4h 決策格", n_rows=len(d), note=f"ts 小時 mod 4 分佈 {seg_off}（全 0 = 對齊 4h 邊界）"),
        dict(grid="bookDepth 1h → 4h", n_rows=len(bdh),
             note=f"每 4h bar 的小時數分佈 {n_h}"),
        dict(grid="1-min 執行格", n_rows=-1,
             note="Track S 不落到 1-min：W1 是 4h maker 配方，衝擊以 4h clip 對簿深計（ws1 儀器界限）"),
    ])
    write_tsv(align, REP / "wc1x_s0_align.tsv")
    ok = cov > 0.99 and mono and fin > 0.999
    out.append("## (c) 接線 assert ＋ 三格對齊統計\n\n" + md(w, 3) + "\n\n"
               "**簿深帶耗盡率（clip 掃描，pooled U9 × 重疊窗；S1 直接消費）**\n\n"
               "> `impact_med_bps` 是**條件於存活格子**的中位（分母隨 clip 變小），"
               "因此在高 clip 端非單調——單調性只在同一組格子內成立（上一條 assert）。"
               "唯一該讀的是 `exhaust_pct`。\n\n"
               + md(exh, 2) + "\n\n" + md(align) + "\n\n"
               f"- 重疊窗 W1 段接到簿深的覆蓋率 = **{cov:.4f}**；$1M clip 衝擊有限比例 = {fin:.4f}；"
               f"衝擊對 clip 單調（限雙邊皆在 ±5 % 帶內）= {mono} → **{'PASS' if ok else 'FAIL'}**\n"
               f"- **儀器界限（S1 必須處理）**：clip 一旦耗盡 ±5 % 帶，`slip_bps` 回 NaN ="
               f"「該 clip 在有界成本下不可執行」，非 0 亦非可外推——S1 於 AUM 掃描時必須把這些"
               f"格子記為 not-executable 而不是丟掉。\n"
               f"- W1 段總數 {len(d)}（dev），重疊窗內 {len(ov)} 段、"
               f"{ov.sym.nunique()} 幣、{ov.ts.min().date()} → {ov.ts.max().date()}\n")
    return d, ok


def main():
    out = ["# wc1x S0 — Track S 審計（流動性代理 / frozen 陷阱 / 接線）\n",
           "> spec `autoresearch/well_cap1/PROMPT_well_cap1.md` Track S。**零訓練、零 RL、"
           "零 alpha 宣稱、dev only**（W1 段 ts + 24h ≤ 2024-12-11，frozen 窗不新讀）。\n"]
    dv, ok_a = part_a(out)
    m, ok_b, stats = part_b(out, dv)
    d, ok_c = part_c(out, dv)
    ok = ok_a and ok_c
    out.append("## S0 判定\n\n"
               f"(a) frozen 切窗 = {'PASS' if ok_a else 'FAIL'} / "
               f"(b) 代理雙 gate = {'PASS（可外推全 dev）' if ok_b else 'FAIL（S1/S2 限 2023-01+）'} / "
               f"(c) 接線 = {'PASS' if ok_c else 'FAIL'}\n\n"
               f"→ **{'S0 通過，S1 可執行' if ok else 'S0 未通過，停工修復'}**"
               f"；S1/S2 樣本範圍 = **{'全 dev' if ok_b else '2023-01-01 起（≈1.9 個 W1 fold）'}**\n")
    (REP / "wc1x_s0_audit.md").write_text("\n".join(out))
    print("\n".join(out))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
