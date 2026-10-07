"""rulelib_htf1 P9 — 「相對 W1 的增量貢獻」統計量校準（HH-378）。

為什麼：`tsmom720_shadow` 進前向的問題不是「賺不賺錢」，而是「它是不是 W1 的同一個載體」
（closure.md:48、research_tree.md:9：56 格 corr 0.3–0.7、尾部同時發生率 7–13× → 立案 0/56）。
ForwardLedger 的 `criteria` 需要一個能判這件事的統計量、視窗與門檻（HH-378）。

本腳本不產生新假說、不改任何配方，只做校準：對 P3 的同一組 56 格，在**完全相同**的口徑下
（`rl1_p3_sweetspot` 的 pos 函式、`rl1_common.pnl` 逐棒帳法、daily basket、W1 ts+1 對齊）
算出兩個候選統計量，並給出它們在 dev 上的分布、shift null、以及**一年視窗的抖動**：

  resid_sharpe_vs_w1  = Sharpe(r_cell − β·r_w1)，β = OLS 斜率（含截距），α 保留在殘差裡
  tail_cooc           = P(cell 落自身最差 5% 日 | W1 落自身最差 5% 日) / 0.05（P3 同式）

一年視窗的抖動是重點：前向只有 ~1 年資料，門檻必須訂在那個解析度之內。

執行：uv run python autoresearch/rulelib_htf1/tools/rl1_p9_incremental.py
輸出：autoresearch/rulelib_htf1/reports/rl1_p9_incremental.{tsv,md}
Zero RL / training；dev < 2024-12-11（`rl1_common.load_4h` 自己切）。
"""
from __future__ import annotations

import sys, time
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.well_gen.rl1_common import load_4h, pnl, w1_daily, UNIVERSE9, REP, MAKER, DEV_END  # noqa: E402
from tools.well_gen.rl1_p1_replay import basket, sh  # noqa: E402
from tools.well_gen.rl1_p3_sweetspot import tsmom_pos, macd_pos, TS_HOURS, KS, BAR_H, STAT0  # noqa: E402
from tools.well_gen.wf1_run import arm_net, build_segments_full  # noqa: E402

SEED = 20261007
N_NULL = 400
Q = 0.05
ROLL_DAYS = 365
FOCUS = ("TSMOM_H24", "L=720h H=24h")


def w1v2_nokeep_daily() -> pd.Series:
    """`sig168 × agree720 × vol_size`＝ForwardLedger 的 `w1v2_nokeep`（wf1 臂 `ov+agree_info`）。

    與 `rl1_common.w1_daily` 同一條路徑（同段表、同 MAKER、同 floor("D") 聚合），只換部位式，
    所以兩個參照載體的讀數可以放在同一張表上。`w1v2` 還多一個 meta-keep 乘數（要訓練），
    而 keep 只會把某些段歸零 → 與本 shadow 的重疊只會更高，不會更低。

    部位式與換手費直接向 `wf1_run.arm_net` 取，不自己複製一份：本格的全部價值在「口徑不自己複製」，
    成本模型或 prev 定義日後若改，這裡要跟著凍結臂一起變、而不是安靜地偏離。
    """
    d = build_segments_full()
    d = d[d.ts + pd.Timedelta(hours=24) <= DEV_END].sort_values(["sym", "ts"])
    net, _ = arm_net(d, use_size=True, use_agree=True, use_keep=False, cost=MAKER)
    return pd.Series(net.to_numpy(), index=d.ts.dt.floor("D").to_numpy()).groupby(level=0).mean().sort_index()


def align(cell_daily: pd.Series, w1s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """P3 的 ts+1 對齊，一字不改：W1 段報酬標在段起點，日籃子標在報酬發生日。"""
    w1a = w1s.copy()
    w1a.index = w1a.index + pd.Timedelta(days=1)
    a = cell_daily.reindex(w1a.index).dropna()
    return a, w1a.reindex(a.index)


def beta_of(a: np.ndarray, w: np.ndarray) -> float:
    v = w.var(ddof=1)
    return float(np.cov(a, w, ddof=1)[0, 1] / v) if v > 1e-18 else np.nan


def resid_sharpe(a: pd.Series, w: pd.Series) -> tuple[float, float]:
    """β 用含截距的 OLS 斜率；**不扣截距**，所以 α 留在殘差裡（扣了殘差均值恆為 0）。"""
    b = beta_of(a.to_numpy(float), w.to_numpy(float))
    return sh(a - b * w, "4h"), b


def tail_cooc(a: pd.Series, w: pd.Series) -> float:
    wb = w <= w.quantile(Q)
    cb = a <= a.quantile(Q)
    return float((wb & cb).sum() / max(1, int(wb.sum())) / Q)


def rolling(a: pd.Series, w: pd.Series, fn) -> pd.Series:
    """逐日起點的 ROLL_DAYS 日曆視窗；**只收滿窗**（觀測數 == ROLL_DAYS）。

    視窗化 null 的每一抽都恰好 ROLL_DAYS 日，所以這一側也必須滿窗，兩邊才是同一個視窗長度口徑。
    放寬成 0.8×ROLL_DAYS 會讓尾端混進 73 個 292–364 日的截尾視窗（HH-383 LOW-3）。
    """
    out = {}
    idx = a.index
    for t in idx:
        m = (idx >= t) & (idx < t + pd.Timedelta(days=ROLL_DAYS))
        if m.sum() < ROLL_DAYS:
            continue
        out[t] = fn(a[m], w[m])
    return pd.Series(out).sort_index()


def cells():
    out = [("TSMOM_H4", h, None) for h in TS_HOURS] + [("TSMOM_H24", h, None) for h in TS_HOURS]
    out += [(f"MACD_{arm}", None, k) for arm in ("zero", "cross", "gated") for k in KS]
    return out


def positions(fam, hours, k, C):
    if fam.startswith("TSMOM"):
        H = 1 if fam == "TSMOM_H4" else 6
        return {s: tsmom_pos(C[s], hours // BAR_H, H) for s in UNIVERSE9}, f"L={hours}h H={H * BAR_H}h"
    arm = fam.split("_")[1]
    pos, fsg = {}, None
    for s in UNIVERSE9:
        pos[s], fsg = macd_pos(C[s], arm, k)
    return pos, f"k={k} ({fsg[0]},{fsg[1]},{fsg[2]})"


def daily_basket(raw, pos) -> pd.Series:
    b = basket({s: pnl(raw[s], pos[s], MAKER) for s in UNIVERSE9}, "4h")
    return b[b.index >= STAT0]


def main() -> None:
    t0 = time.time()
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    C = {s: raw[s].c.to_numpy(float) for s in UNIVERSE9}
    w1 = w1_daily()
    w1s = w1[w1.index >= STAT0]

    rows, focus = [], None
    for fam, hours, k in cells():
        pos, param = positions(fam, hours, k, C)
        a, w = align(daily_basket(raw, pos), w1s)
        rs, b = resid_sharpe(a, w)
        co = tail_cooc(a, w)
        rows.append(dict(family=fam, param=param, n_days=len(a), sharpe=sh(a, "4h"),
                         corr_w1=float(np.corrcoef(a, w)[0, 1]), beta_w1=b,
                         resid_sharpe_vs_w1=rs, tail_cooc=co))
        if (fam, param) == FOCUS:
            focus = dict(pos=pos, a=a, w=w, rs=rs, beta=b, cooc=co)
        print(f"{fam:11s} {param:22s} sharpe {rows[-1]['sharpe']:+.3f} corr {rows[-1]['corr_w1']:+.3f} "
              f"beta {b:+.3f} resid {rs:+.3f} cooc {co:4.1f} [{time.time() - t0:.0f}s]", flush=True)

    D = pd.DataFrame(rows)
    D.to_csv(REP / "rl1_p9_incremental.tsv", sep="\t", index=False, float_format="%.4f")
    assert focus is not None, "FOCUS cell 不在 cells() 裡"

    def q(x, p):
        x = np.asarray(x, float)
        return float(np.percentile(x[np.isfinite(x)], p))

    def against(ref_name: str, ref: pd.Series) -> list[str]:
        """focus cell 對一個參照載體的全套校準：觀測值 + shift null + ROLL_DAYS 視窗抖動。"""
        a, w = align(daily_basket(raw, focus["pos"]), ref)
        rs, b = resid_sharpe(a, w)
        co = tail_cooc(a, w)
        nrs, nco = np.empty(N_NULL), np.empty(N_NULL)
        for d in range(N_NULL):
            sft = {s: np.roll(focus["pos"][s], int(rng.integers(30, len(focus["pos"][s]) - 30))) for s in UNIVERSE9}
            na, nw = align(daily_basket(raw, sft), ref)
            nrs[d], _ = resid_sharpe(na, nw)
            nco[d] = tail_cooc(na, nw)
        # 視窗化 null：門檻要訂在**前向視窗長度**上，不是 1805 日上。每一draw 打亂時序後
        # 再隨機取一段 ROLL_DAYS 的子窗，所以這個分布同時含「沒有真實時機」與「只有一年」兩種雜訊。
        wrs, wco = np.empty(N_NULL), np.empty(N_NULL)
        for d in range(N_NULL):
            sft = {s: np.roll(focus["pos"][s], int(rng.integers(30, len(focus["pos"][s]) - 30))) for s in UNIVERSE9}
            na, nw = align(daily_basket(raw, sft), ref)
            t = na.index[int(rng.integers(0, max(1, len(na) - ROLL_DAYS)))]
            m = (na.index >= t) & (na.index < t + pd.Timedelta(days=ROLL_DAYS))
            wrs[d], _ = resid_sharpe(na[m], nw[m])
            wco[d] = tail_cooc(na[m], nw[m])
        r_rs = rolling(a, w, lambda x, y: resid_sharpe(x, y)[0])
        r_co = rolling(a, w, tail_cooc)
        blend = sh((a + w) / 2, "4h")
        n_tail = int((w <= w.quantile(Q)).sum())
        # 刻度要用**實測**尾部日數，不是 round(ROLL_DAYS * Q)：quantile(Q) 在 ROLL_DAYS 個觀測上
        # 圈到的是 19 日（不是 18），兩者給的格距差 1.11 vs 1.05（HH-383 LOW-4）。
        wr = w.iloc[:ROLL_DAYS]
        n_tail_roll = int((wr <= wr.quantile(Q)).sum())
        print(f"  [{ref_name}] resid {rs:+.3f} cooc {co:.2f} null_p95 {q(nrs, 95):+.3f}/{q(nco, 95):.2f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        return [f"## 參照載體 `{ref_name}`（同窗 Sharpe {sh(w, '4h'):+.4f}，對齊後 {len(a)} 日）",
                "",
                "| 量 | 觀測值 | shift null p05 | p50 | p95 | 單尾 p |", "|---|---|---|---|---|---|",
                f"| `corr` | {float(np.corrcoef(a, w)[0, 1]):+.4f} | — | — | — | — |",
                f"| `beta`（OLS 斜率） | {b:+.4f} | — | — | — | — |",
                f"| **`resid_sharpe_vs_{ref_name}`** | **{rs:+.4f}** | {q(nrs, 5):+.4f} | {q(nrs, 50):+.4f} | "
                f"{q(nrs, 95):+.4f} | {float((nrs >= rs).mean()):.4f} |",
                f"| **`tail_cooc_vs_{ref_name}`** | **{co:.4f}** | {q(nco, 5):.4f} | {q(nco, 50):.4f} | "
                f"{q(nco, 95):.4f} | {float((nco <= co).mean()):.4f} |",
                f"| 50/50 等權混合 Sharpe | {blend:+.4f} | — | — | — | — |",
                "",
                f"`resid_sharpe` 的 null 是單尾「越大越好」；`tail_cooc` 的 null 是單尾「越小越好」。",
                f"全窗 {ref_name} 最差 5% 日共 {n_tail} 日 → 全窗 `tail_cooc` 的刻度 {1 / n_tail / Q:.4f}；",
                f"{ROLL_DAYS} 日視窗實測 {n_tail_roll} 個尾部日（`quantile({Q})` 在 {ROLL_DAYS} 個觀測上圈到的數量，"
                f"滿窗皆同）→ 刻度 {1 / n_tail_roll / Q:.4f}，",
                "也就是門檻只能放在這個間距的格點之間，寫到小數第二位是假精度。",
                "",
                f"### {ROLL_DAYS} 日視窗的 shift null（**門檻就是訂在這一列上**，n={N_NULL}）",
                "",
                "| 量 | p05 | p25 | p50 | p75 | p95 |", "|---|---|---|---|---|---|",
                f"| `resid_sharpe_vs_{ref_name}` | {q(wrs, 5):+.3f} | {q(wrs, 25):+.3f} | {q(wrs, 50):+.3f} | "
                f"{q(wrs, 75):+.3f} | {q(wrs, 95):+.3f} |",
                f"| `tail_cooc_vs_{ref_name}` | {q(wco, 5):.2f} | {q(wco, 25):.2f} | {q(wco, 50):.2f} | "
                f"{q(wco, 75):.2f} | {q(wco, 95):.2f} |",
                "",
                f"### {ROLL_DAYS} 日視窗的抖動（dev 內逐日起點、**滿窗** {ROLL_DAYS} 日 n={len(r_rs)}）",
                "",
                "| 量 | min | p05 | p25 | p50 | p75 | p95 | max |", "|---|---|---|---|---|---|---|---|",
                f"| `resid_sharpe_vs_{ref_name}` | {r_rs.min():+.3f} | {q(r_rs, 5):+.3f} | {q(r_rs, 25):+.3f} | "
                f"{q(r_rs, 50):+.3f} | {q(r_rs, 75):+.3f} | {q(r_rs, 95):+.3f} | {r_rs.max():+.3f} |",
                f"| `tail_cooc_vs_{ref_name}` | {r_co.min():.2f} | {q(r_co, 5):.2f} | {q(r_co, 25):.2f} | "
                f"{q(r_co, 50):.2f} | {q(r_co, 75):.2f} | {q(r_co, 95):.2f} | {r_co.max():.2f} |",
                ""]

    L = ["# rl1_p9 — 相對 W1 的增量貢獻統計量校準（HH-378）",
         "",
         "口徑與 P3 完全相同（`rl1_p3_sweetspot` 的 pos、`rl1_common.pnl` 逐棒、daily basket、ts+1 對齊）。",
         f"dev < 2024-12-11、統計窗 {STAT0} 起、maker 2bps、shift null {N_NULL}、滾動視窗 {ROLL_DAYS} 日曆日。",
         "",
         "兩個參照載體：`w1`＝P3 已發表的對照（`sig168` only，wg2 臂 2）；",
         "`w1v2_nokeep`＝**ForwardLedger 實際記的那一條**（`sig168 × agree720 × vol_size`）。",
         "後者的 `agree720` 把 720h 載體當閘門，所以重疊有一部分是結構性的、不是實測出來的。",
         "",
         "## focus cell：TSMOM_H24 L=720h H=24h",
         "",
         f"自身 Sharpe {sh(focus['a'], '4h'):+.4f}（P3 TSV 第 24 列 `sharpe_maker` 1.6286）。",
         ""]
    L += against("w1", w1s)
    L += against("w1v2_nokeep", w1v2_nokeep_daily())
    L += ["## 56 格分布（對照載體 `w1`；全表見 `rl1_p9_incremental.tsv`）",
          "",
          "| 量 | min | p05 | p50 | p95 | max |", "|---|---|---|---|---|---|",
          f"| `resid_sharpe_vs_w1` | {D.resid_sharpe_vs_w1.min():+.3f} | {q(D.resid_sharpe_vs_w1, 5):+.3f} | "
          f"{q(D.resid_sharpe_vs_w1, 50):+.3f} | {q(D.resid_sharpe_vs_w1, 95):+.3f} | {D.resid_sharpe_vs_w1.max():+.3f} |",
          f"| `tail_cooc` | {D.tail_cooc.min():.2f} | {q(D.tail_cooc, 5):.2f} | {q(D.tail_cooc, 50):.2f} | "
          f"{q(D.tail_cooc, 95):.2f} | {D.tail_cooc.max():.2f} |",
          ""]
    (REP / "rl1_p9_incremental.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"[{time.time() - t0:.0f}s] wrote {REP / 'rl1_p9_incremental.md'}")


if __name__ == "__main__":
    main()
