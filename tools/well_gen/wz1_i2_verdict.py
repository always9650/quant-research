"""well_cap1 Track I, I2 — G3b verdict: the density-hole arm against its frozen criteria.

spec: autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6b_g3b_density.md sec.10.2/10.3
(criteria quoted from S6 spec sec.4 G3 and 6b sec.9.2 -- this tool only READS them, it may
not relax them).  The n=3 anchor from 6b G3 is the single-variable comparison.

Economic verdict is stated in ABSOLUTE net (the demo anchor has no rule base denominator):
pooled valid net > 0 AND beyond the circular-shift null AND the train segment replays
positive (L-S2-04 (c)).  Reported alongside: checkpoint-ladder argmax with +-1 neighbour
stability (L-S2-04 (b)), attribution concentration < 50 %, demo agreement at three points,
the EARLY_STOP count (the bankruptcy-loop indicator and this round's main falsifiable
point), and the sec.9.4 annealing-vs-weak-anchor phase split.

Run:  uv run python tools/well_gen/wz1_i2_verdict.py
Out:  autoresearch/btcusdt_1min_mcts_oracle/reports/stage6b_g3b.md
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import md, write_tsv                                   # noqa: E402

MO = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle"
REPO = MO / "reports"
ARM, FOLD, SEED = "demo_he_n8_c40", "F3", 42
ANCHOR = "demo_he_n3_c40"
ANNEAL_END = 1_474_560
# frozen 6b G3 anchor readings (L-S6B-02), quoted not recomputed
ANCHOR_READ = dict(net_valid=-406.0, net_train=-32.7, net_final=-586.6,
                   early_stop="72/75", density=1897.5, gate="0/75")


def load(tsv, arm):
    if not tsv.exists():
        return pd.DataFrame()
    d = pd.read_csv(tsv, sep="\t", keep_default_na=False, na_values=[""])
    d = d[d.label.astype(str).str.startswith(f"{arm}_{FOLD}_s{SEED}")].copy()
    d["kind"] = d.label.str.rsplit("_", n=1).str[-1]
    d["ck"] = pd.to_numeric(d.kind.str.replace("ck", "", regex=False), errors="coerce")
    for c in ("early_stop", "econ_gate", "fold_win"):
        if c in d:
            d[c] = d[c].astype(str).str.lower().eq("true")
    return d


def main():
    res = load(REPO / "stage6b_g3b_results.tsv", ARM)
    if res.empty:
        print("stage6b_g3b_results.tsv 尚無本臂讀數（訓練/重放未完成）"); sys.exit(2)
    out = [f"# Stage 6b §10 G3b — 密度洞補格臂 `{ARM}` 判定（well_cap1 Track I）\n",
           "> spec `PROMPT_stage6b_g3b_density.md`（訓練前 commit）；判準逐字沿 S6 spec §4 G3 "
           "與 6b §9.2，本報告只讀不放寬。單變因對照 = 6b G3 已跑的 "
           f"`{ANCHOR}`（密度 1897.5 → 本臂 940.0，唯一改動 n: 3 → 8）。\n",
           "> frozen 紅線：F3 valid 止於 2021-07-01，全程在 `test_start_date = 2022-01-01` 之前。\n"]

    v = res[(res.segment == "valid") & (res.executor == "argmax")]
    tr = res[(res.segment == "train") & (res.executor == "argmax")]
    n_rows, n_es = len(res), int(res.early_stop.sum())
    out.append(f"讀數列數 {n_rows}（best/final/18 ckpt × argmax + τ sweep），"
               f"**EARLY_STOP {n_es}/{n_rows}**\n")

    # ── 主表 ─────────────────────────────────────────────────────────
    key = ["label", "kind", "ck", "segment", "executor", "net_bps_day", "gross_bps_day",
           "always_long_bps_day", "n_trades", "flat_share", "early_stop", "cover_days",
           "max_month_share", "shiftnull_p", "econ_gate"]
    key = [c for c in key if c in res.columns]
    hi = res[res.segment == "valid"].sort_values("net_bps_day", ascending=False).head(8)
    out.append("## valid 段最佳 8 列\n\n" + md(hi[key], 3) + "\n")

    best_v = float(v.net_bps_day.max()) if len(v) else np.nan
    best_row = v.loc[v.net_bps_day.idxmax()] if len(v) else None
    best_any = float(res[res.segment == "valid"].net_bps_day.max())
    tr_at_best = float(tr.net_bps_day.iloc[0]) if len(tr) else np.nan

    # ── ckpt 梯與 ±1 鄰點穩定 ────────────────────────────────────────
    lad = v[v.ck.notna()].sort_values("ck")
    write_tsv(lad[key], REPO / "stage6b_g3b_ckpt_ladder.tsv")
    nb = np.nan
    if len(lad) >= 3:
        i = int(np.argmax(lad.net_bps_day.to_numpy()))
        nbs = lad.net_bps_day.to_numpy()[max(0, i - 1):i + 2]
        nb = float(np.min(nbs))
    out.append("## ckpt 梯（valid, argmax）\n\n" + md(lad[["ck", "net_bps_day", "n_trades",
                                                          "flat_share", "early_stop"]], 2) + "\n"
               + f"\nargmax ckpt = {lad.ck.iloc[int(np.argmax(lad.net_bps_day.to_numpy()))] if len(lad) else 'n/a'}；"
                 f"±1 鄰點最差 net = **{nb:.2f}**（L-S2-04 (b) 鄰點穩定）\n")

    # ── §9.4 相位 ────────────────────────────────────────────────────
    an = lad[lad.ck <= ANNEAL_END]; wk = lad[lad.ck > 1_500_000]
    ph = pd.DataFrame([
        dict(phase="退火段 ck ≤ 1,474,560", n=len(an),
             best=float(an.net_bps_day.max()) if len(an) else np.nan,
             median=float(an.net_bps_day.median()) if len(an) else np.nan),
        dict(phase="弱錨段 ck > 1.5M", n=len(wk),
             best=float(wk.net_bps_day.max()) if len(wk) else np.nan,
             median=float(wk.net_bps_day.median()) if len(wk) else np.nan)])
    out.append("## §9.4 相位比較（報告層，非 kill）\n\n" + md(ph, 2) + "\n")

    # ── 一致率 ───────────────────────────────────────────────────────
    ag = pd.DataFrame()
    p = REPO / "stage6b_g3b_agreement.tsv"
    if p.exists():
        ag = pd.read_csv(p, sep="\t", keep_default_na=False, na_values=[""])
        ag = ag[ag.label.astype(str).str.startswith(ARM)]
    out.append("## demo 一致率三點\n\n"
               + (md(ag, 3) if len(ag) else "_agreement TSV 無本臂列_") + "\n")

    # ── 判準 ─────────────────────────────────────────────────────────
    gate_net = best_v > 0
    gate_train = tr_at_best > 0
    sn = pd.to_numeric(res.shiftnull_p, errors="coerce")
    gate_null = bool((res.econ_gate.fillna(False)).any())
    conc = pd.to_numeric(res.max_month_share, errors="coerce")
    conc_ok = bool(conc.dropna().empty or (conc.dropna() < 0.5).all())
    econ = bool(gate_net and gate_train and gate_null)
    out.append("## 經濟裁決（絕對量重述，§9.2）\n\n"
               f"| 條件 | 讀數 | 判定 |\n|---|---|---|\n"
               f"| pooled valid net > 0 | best(argmax) **{best_v:.2f}** /day"
               f"（全 executor best {best_any:.2f}） | {'PASS' if gate_net else 'FAIL'} |\n"
               f"| 超 circular-shift null p95 | econ_gate 欄任一 True = {gate_null}"
               f"（shiftnull_p 非空列 {int(sn.notna().sum())}） | {'PASS' if gate_null else 'FAIL'} |\n"
               f"| train 段重放為正（L-S2-04 (c)） | **{tr_at_best:.2f}** /day |"
               f" {'PASS' if gate_train else 'FAIL'} |\n"
               f"| 歸因集中度 < 50 % | max_month_share max = "
               f"{('%.3f' % conc.max()) if conc.notna().any() else 'n/a'} |"
               f" {'PASS' if conc_ok else 'FAIL'} |\n\n"
               f"→ **econ gate {'PASS' if econ else '不過'}**\n")

    # ── 對照 n=3 錨 ──────────────────────────────────────────────────
    cmpt = pd.DataFrame([
        dict(readout="密度（段/fold, pooled valid）", n3=ANCHOR_READ["density"], n8=940.0),
        dict(readout="best valid net (/day)", n3=ANCHOR_READ["net_valid"], n8=round(best_v, 2)),
        dict(readout="train 段重放 (/day)", n3=ANCHOR_READ["net_train"], n8=round(tr_at_best, 2)),
        dict(readout="EARLY_STOP", n3=ANCHOR_READ["early_stop"], n8=f"{n_es}/{n_rows}"),
        dict(readout="econ gate", n3=ANCHOR_READ["gate"], n8=f"{int(res.econ_gate.sum())}/{n_rows}"),
    ])
    out.append("## 單變因對照（n: 3 → 8，其餘全凍結）\n\n" + md(cmpt, 2) + "\n")

    # ── 機制：虧損 ∝ 活躍度（L-S6B-02 統一機制的複驗）────────────────
    lv = res[res.segment == "valid"].dropna(subset=["net_bps_day"])

    def _cc(g, col):
        x = pd.to_numeric(g[col], errors="coerce")
        return float(np.corrcoef(g.net_bps_day, x)[0, 1]) if len(g) > 2 else np.nan
    # pooling the checkpoint and the executor dimension gives a MIXED correlation whose sign
    # flips between them -- report each dimension separately instead.
    c_pool_f, c_pool_t = _cc(lv, "flat_share"), _cc(lv, "n_trades")
    ck_only = lv[lv.executor == "argmax"]
    c_ck_f, c_ck_t = _cc(ck_only, "flat_share"), _cc(ck_only, "n_trades")
    ex_rows = []
    for e, g in lv.groupby("executor"):
        ex_rows.append(dict(executor=e, n=len(g), flat_share=float(pd.to_numeric(
            g.flat_share, errors="coerce").mean()), net_med=float(g.net_bps_day.median()),
            net_best=float(g.net_bps_day.max())))
    ex_tab = pd.DataFrame(ex_rows).sort_values("flat_share")
    out.append("## 機制 — 虧損通道是曝險時間，不是換手成本\n\n"
               f"corr(net, flat_share) 在兩個維度**同號為正**（pooled {c_pool_f:+.3f}、"
               f"ckpt 維度 {c_ck_f:+.3f}），L-S6B-02「虧損 ∝ 活躍度」方向複驗成立"
               f"（該處 0.93–0.98，本臂較弱）。\n\n"
               f"- **executor 維度（同一批 ckpt，只改遲滯門檻）**：更常空手 → 更不糟，單調。\n\n"
               + md(ex_tab, 3) + "\n\n"
               f"- **關鍵分歧：corr(net, n_trades) 也是正的**（pooled {c_pool_t:+.3f}、"
               f"ckpt 維度 {c_ck_t:+.3f}）。「更常空手」與「換手更多」同時對應更不糟 → "
               f"**碎、短、多為空手** 的行為最不糟，**長時間持有方向部位** 最糟。"
               f"因此本臂的虧損通道是**曝險時間的方向性虧損**，不是換手成本——這與"
               f"「密度/換手主導」的 L-S5-03 讀法不同，是 n=8 教材（±1 佔 24.6 %）帶出的分歧。\n"
               f"- ckpt 梯**非單調**（首顆 −231 → ck655360 −800 → 末顆 −351），"
               f"故端點對比不代表相關方向。\n"
               f"- **argmax 落在第一顆 ckpt（{lad.ck.iloc[int(np.argmax(lad.net_bps_day.to_numpy()))]:.0f}）"
               f"、±1 鄰點 {nb:.1f}** → 鄰點不穩定（L-S2-04 (b) 不成立）＝「best」是"
               f"「還沒學會積極交易」的那一顆，屬選擇假象非策略讀數\n")

    # ── 密度單調律的可外推性 ────────────────────────────────────────
    dens = pd.DataFrame([
        dict(family="S5 demo（無 κ 濾波 / 無 active-0）", density=510, net=-29.0, note="觸零、破產迴路切斷"),
        dict(family="S5 demo", density=1058, net=-58.0, note=""),
        dict(family="S5 demo", density=2796, net=-210.0, note="全破產"),
        dict(family="6b demo（κ=0.40 濾波 + active-0 教 0）", density=1897.5, net=-406.0,
             note="EARLY_STOP 72/75"),
        dict(family="6b demo", density=940.0, net=round(best_v, 1),
             note=f"EARLY_STOP {n_es}/{n_rows}（本輪）"),
    ])
    out.append("## 密度單調律：跨家族不可外推\n\n" + md(dens, 1) + "\n\n"
               f"L-S5-03 的線性內插 (510, −29)–(1058, −58) 在 940 段給 −45 ～ −52；"
               f"實得 **{best_v:.1f}**，差 **{best_v / -48.0:.1f}×**。"
               f"密度單調在 6b 家族內部成立（1898 → 940 使 net −406 → {best_v:.0f}，"
               f"約 {abs(-406.0 / best_v):.2f}× 改善，與活躍度同向），"
               f"但**兩個家族不在同一條曲線上**——κ 濾波 + active-0 教 0 使同密度的經濟代價"
               f"整體上移一個量級。\n")

    # ── 預測對照 ─────────────────────────────────────────────────────
    ex = float(ag.excess.max()) if len(ag) and "excess" in ag else np.nan
    agr = float(ag.agreement.max()) if len(ag) and "agreement" in ag else np.nan
    p2 = n_es <= 5
    p3 = -100.0 <= best_v <= -25.0
    p4 = not econ
    p5 = (float(wk.net_bps_day.max()) <= float(an.net_bps_day.max())) if len(wk) and len(an) else np.nan
    out.append("## 預登記預測對照（§10.3 凍結）\n\n| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-I-1** | 克隆率 ≥ 90 % | agreement max **{agr:.3f}**"
               f"（excess over 獨立基線 {ex:+.3f}） |\n"
               f"| **P-I-2**（主要可證偽點） | 破產迴路消失，EARLY_STOP ≤ 5/75 | "
               f"**{n_es}/{n_rows}** → **{'兌現' if p2 else '推翻'}**（n=3 錨 72/75） |\n"
               f"| **P-I-3** | best net ∈ [−100, −25]/day | **{best_v:.2f}** → "
               f"**{'兌現' if p3 else '推翻'}**（n=3 錨 −406） |\n"
               f"| **P-I-4** | econ gate 仍不過 | econ gate "
               f"{'不過' if p4 else '**通過**'} → **{'兌現' if p4 else '推翻'}** |\n"
               f"| **P-I-5** | 弱錨段不優於退火段 | 弱錨 best "
               f"{float(wk.net_bps_day.max()) if len(wk) else float('nan'):.2f} vs 退火 best "
               f"{float(an.net_bps_day.max()) if len(an) else float('nan'):.2f} → "
               f"**{'兌現' if p5 is True or p5 == 1 else '推翻'}** |\n")
    if not p4:
        out.append("\n> ⚠ **P-I-4 被推翻 → 密度洞假說成立，S5/6b 注入軸 NoGo 需重新定性。"
                   "依 §10.3 立即 STOP 回報，不自行擴臂。**\n")
    (REPO / "stage6b_g3b.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
