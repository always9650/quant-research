"""well_session1 P4 (= A, RECORD ONLY) — the W1 six rebalance phases, laid out.

wc1 P3 reported "T0 six intraday phases, range 0.315" as a null band only, never as a table.
The user asked for the table anyway.  P4 rebuilds `reb = arange(L720 + r, n - H, H)` for r in
0..5 -- six parallel universes on the same data with the same rules, differing ONLY in the
rebalance phase -- so that session and symbol can be decoupled (in the live phase assignment they
are perfectly collinear; see P0 D).

DEGENERACY, stated up front (this is why P4 is a record and not a case):
  1. only 6 cells, and they are 4 h apart -- there is no resolution below 4 h;
  2. in the live assignment phase is perfectly collinear with symbol (P0 D: inside the bookDepth
     window U9 occupies exactly 3 UTC hours), so any per-phase P&L is also a per-symbol P&L;
  3. every segment HOLDS for 24 h and therefore spans every session -- segment P&L cannot be
     attributed to the session in which the segment was opened at all.
  => not filed, not a case, does not enter the live recipe.

Null (L-WC1-01 (iii)): if phase does not matter, the six offsets 0..5 are exchangeable with any
six offsets; the null band for "Sharpe range over 6 universes" is therefore the range over six
RANDOM index offsets, resampled.

Run:  uv run python tools/well_gen/ws1_p4_phase.py
Out:  autoresearch/well_session1/reports/ws1_p4_phase.md (+ ws1_p4_*.tsv)
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import REP, hour_index, NY, md, write_tsv                    # noqa: E402
from tools.well_gen.wf1_run import MAKER, sharpe, L168, L720, H, SEG_PER_YEAR               # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close                          # noqa: E402

SEG_DEV_END = pd.Timestamp("2024-12-11")
H24 = pd.Timedelta(hours=24)
N_NULL = 200
SEED = 0
_CLOSE = {}


def close_of(sym):
    if sym not in _CLOSE: _CLOSE[sym] = load_close(sym, "4hour")
    return _CLOSE[sym]


def universe(offset):
    """W1 overlay+agree segments (dev) with the rebalance grid shifted by `offset` 4h bars."""
    rows = []
    for s in UNIVERSE9:
        c = close_of(s); arr = c.to_numpy(); n = len(arr)
        if n <= L720 + H + offset: continue
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        dev_m = np.asarray(c.index < SEG_DEV_END)
        sd = sigma[dev_m]; sstar = float(np.nanmedian(sd[~np.isnan(sd)]))
        reb = np.arange(L720 + offset, n - H, H)
        sig1 = np.sign(arr[reb] - arr[reb - L168]); sig7 = np.sign(arr[reb] - arr[reb - L720])
        rows.append(pd.DataFrame({
            "sym": s, "ts": c.index[reb], "sig1": sig1, "sig7": sig7,
            "seg_fwd": arr[reb + H] / arr[reb] - 1.0,
            "vol_size": np.clip(sstar / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5)}))
    d = pd.concat(rows, ignore_index=True)
    d = d[(d.ts + H24 <= SEG_DEV_END) & d.vol_size.notna()].sort_values(["sym", "ts"]).reset_index(drop=True)
    pos = np.where(d.sig1 == d.sig7, d.sig1, 0.0) * d.vol_size.to_numpy()
    prev = d.assign(_p=pos).groupby("sym")._p.shift(1).fillna(0.0).to_numpy()
    d["pos"] = pos
    d["net"] = pos * d.seg_fwd.to_numpy() - np.abs(pos - prev) * MAKER
    d["day"] = d.ts.dt.floor("D")
    return d


def basket(d):
    return d.groupby("day").net.mean()


def main():
    t0 = time.time()
    out = ["# ws1 P4 — W1 六相位（A，記錄件）\n",
           "> 零訓練、零 frozen 讀取（段 ts + 24h ≤ 2024-12-11）。**定性 = 記錄件，不立案、不進 live 配方**——"
           "退化理由見下方三點。\n"]
    rows, baskets, mats, U = [], {}, {}, {}
    for r in range(6):
        d = universe(r); U[r] = d; b = basket(d); baskets[r] = b
        rows.append(dict(offset=r, sharpe=round(sharpe(b), 3),
                         ann_pct=round(float(b.mean() * 365 * 100), 2), n_seg=len(d), n_day=len(b),
                         expo=round(float((d.pos != 0).mean()), 3),
                         turn=round(float(np.abs(d.pos.to_numpy() - d.assign(_p=d.pos).groupby("sym")._p.shift(1).fillna(0.0).to_numpy()).mean()), 3),
                         hours_utc="/".join(str(h) for h in sorted(d.groupby("sym").ts.apply(
                             lambda s: int(pd.Series(hour_index(s + pd.Timedelta(hours=4))).mode()[0])).unique()))))
        mats[r] = d.groupby("sym").apply(lambda g: sharpe(g.groupby("day").net.mean()), include_groups=False)
    t = pd.DataFrame(rows); write_tsv(t, REP / "ws1_p4_phases.tsv")
    rng_obs = float(t.sharpe.max() - t.sharpe.min())
    out.append("## 六個平行宇宙（同資料、同規則，只改換倉相位）\n\n" + md(t, 3)
               + f"\n\n六相位 Sharpe 極差 = **{rng_obs:.3f}**（wc1 P3 的 T0 讀數 0.315 同量級）。"
                 "`hours_utc` = 該宇宙下 U9 各幣的決策 UTC 小時（眾數）。\n")

    # symbol x phase decoupling
    M = pd.DataFrame(mats); M.columns = [f"r{r}" for r in range(6)]
    M["sym_mean"] = M.mean(axis=1).round(3)
    M = M.round(3); M.loc["phase_mean"] = M.mean(axis=0).round(3)
    write_tsv(M.reset_index(), REP / "ws1_p4_sym_phase.tsv")
    out.append("## symbol × phase 解耦（每格 = 該幣在該宇宙的 Sharpe）\n\n" + md(M.reset_index(), 3)
               + "\n\n> 每個 symbol 都走遍 6 個相位 → 相位邊際（`phase_mean` 列）已與 symbol 解耦。"
                 "相位邊際極差 = "
                 f"**{float(M.loc['phase_mean'][[f'r{r}' for r in range(6)]].max() - M.loc['phase_mean'][[f'r{r}' for r in range(6)]].min()):.3f}**；"
                 f"symbol 邊際極差 = **{float(M['sym_mean'][:-1].max() - M['sym_mean'][:-1].min()):.3f}**"
                 "——後者遠大於前者即「載體選擇 ≫ 相位選擇」。\n\n"
                 "> 水位說明：此處 Sharpe 1.7–2.0 是**全 dev（2017–2024，含 2021 牛市）× overlay+agree、"
                 "不含 meta-keep** 的段級讀數，與 frozen 窗的 W1v2 +0.351 不同口徑，"
                 "只可作**相位之間的相對比較**。\n")

    # ── null: shuffled-sign reference band (wc1 P1 methodology, L-WC1-01 (iii)) ──
    # Two earlier candidates are WRONG and are recorded as such:
    #   (a) six arbitrary random offsets -> p50 1.10; a large offset truncates the sample and blows
    #       the Sharpe up, so that measures truncation, not phase.
    #   (b) six same-phase universes (offset = r + 6k) -> p50 0.059; DEGENERATE, because H = 6 bars
    #       = 24 h means every universe tiles the calendar with 24 h blocks, so offset r+6k is the
    #       SAME tiling as r, merely trimmed by k days.  There is no seventh tiling: the six phases
    #       are the whole population, so no exchangeable resampling of them exists.
    # What is left is wc1 P1's reference band: keep exposure, vol_size and the agree mask, replace
    # only the DIRECTION by each symbol's own sign series circularly shifted by a random number of
    # days (preserves sign persistence, destroys sign-return alignment), and read the 6-phase range
    # that arises by luck.
    rng = np.random.default_rng(SEED)
    sign_by_day = {}
    for sym, g in U[0].groupby("sym"):
        sign_by_day[sym] = (g.day.to_numpy(), np.sign(g.sig1.to_numpy()))
    nulls = []
    for _ in range(N_NULL):
        smap = {}
        for sym, (days, sg) in sign_by_day.items():
            k = int(rng.integers(1, len(sg)))
            smap[sym] = pd.Series(np.roll(sg, k), index=days)
        sh = []
        for r in range(6):
            d = U[r]
            newsig = np.array([smap[sy].get(dy, 0.0) for sy, dy in zip(d.sym, d.day)])
            pos = newsig * np.abs(d.pos.to_numpy())          # keep |pos| = agree mask x vol_size
            prev = pd.DataFrame({"sym": d.sym, "p": pos}).groupby("sym").p.shift(1).fillna(0.0).to_numpy()
            net = pos * d.seg_fwd.to_numpy() - np.abs(pos - prev) * MAKER
            sh.append(sharpe(pd.Series(net, index=d.index).groupby(d.day.to_numpy()).mean()))
        nulls.append(float(np.nanmax(sh) - np.nanmin(sh)))
    nulls = np.array(nulls)
    p95 = float(np.quantile(nulls, 0.95))
    out.append("## Null（shuffled-sign 參照帶，沿 wc1 P1 / L-WC1-01 (iii)）\n\n"
               "保留曝險、`vol_size` 與 agree mask，只把**方向**換成該幣自身有號序列的隨機整日環狀平移"
               "（保留符號續存性、破壞符號與報酬的對齊），讀「純靠運氣能拿到多大的六相位極差」。\n\n"
               f"觀測極差 **{rng_obs:.3f}** vs shuffled-sign null：p50 {np.median(nulls):.3f}、"
               f"p95 {p95:.3f}、p99 {np.quantile(nulls, 0.99):.3f}（{N_NULL} 次重抽）"
               f" → **{'超過' if rng_obs > p95 else '未超過'} p95**。\n\n"
               "> **兩個被否決的 null 記錄在案**（時鐘臂 null 的兩個陷阱）：\n"
               "> (a) 「六個任意隨機 offset」→ p50 1.10。大 offset 截斷樣本使 Sharpe 爆炸，量到的是截斷不是相位。\n"
               "> (b) 「六個同相位宇宙（offset = r + 6k）」→ p50 0.059，**退化**：H = 6 根 4h bar = 24 h，"
               "每個宇宙都用 24 h 塊完整鋪滿日曆，所以 offset r+6k 與 r 是**同一組切塊**、只在頭尾各裁掉 k 天。"
               "六個相位就是全部母體，不存在第七個切塊 → 沒有可交換重抽。\n")
    write_tsv(pd.DataFrame({"null_range": nulls.round(4)}), REP / "ws1_p4_null.tsv")
    out.append("## 退化限制（寫在結論之前）\n\n"
               "1. **只有 6 格**、間距 4 h — 4 h 以下沒有解析度（wc1 P1 已在分鐘級掃過、平坦）。\n"
               "2. **live 配置下相位與 symbol 完全共線**（P0 D：bookDepth 窗內 U9 只佔 3 個 UTC 小時），"
               "所以任何「per-phase 損益」同時也是「per-symbol 損益」；P4 之所以能解耦，"
               "只因為它是**反事實重建**，不是 live 可觀測的自由度。\n"
               "3. **每段持有 24 h、涵蓋全部時段** → 段損益在原理上就不可歸因至單一時段；"
               "相位只改變「在哪個時刻切段」，不改變「暴露在哪些時段」。\n")
    out.append("## 預登記預測對照\n\n| 預測 | 內容 | 結果 |\n|---|---|---|\n"
               f"| **P-WS1-5** | 六相位極差複現 wc1 ~0.315 量級且不超過相位 jitter null → A 收口 | "
               f"觀測 {rng_obs:.3f}、shuffled-sign null p95 {p95:.3f} → "
               f"**{'成立' if rng_obs <= p95 else '不成立'}** |\n")
    (REP / "ws1_p4_phase.md").write_text("\n".join(out))
    print("\n".join(out)); print(f"\n[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
