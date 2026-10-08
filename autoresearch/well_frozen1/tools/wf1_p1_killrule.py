"""well_frozen1 補格 P1 — R2 觀察清單的 rolling kill 判準校準（HH-459）。

為什麼：L-WF1-03（`reports/wf1_read.md:60-61`）說 R2 的監測量是**事件段報酬的 rolling 讀數**、
不是年曆 Sharpe，但沒給視窗長度與門檻 → ForwardLedger `r2_conviction` 的 `criteria` 至今是
占位 `sharpe >= 0`（`docs/recipes/r2_conviction.md` §6）。本腳本不產生假說、不改配方，
只把那兩個值算出來。

**規則在 `../design_killrule.md` 已凍結（commit e516baf / 31ee40a，早於本檔）**，本檔只執行它：
A 量測儀器事實（事件率 e）→ B 代入規則得 N、k → C 在該長度上重跑 shift null → D dev 回放誤殺。
B 的 N 由 A 的量測決定，腳本沒有可調的視窗參數——這是本張 issue 的預註冊紀律。

載體一字不改，就是 wg2 A2 的 `R2_conviction`（`tools/well_gen/wf1_run.py:123-147`）。
dev < 2024-12-11，零凍結接觸（參考窗的事件段數用 dev 量測率外推，不去數凍結窗）。

執行：uv run python autoresearch/well_frozen1/tools/wf1_p1_killrule.py
輸出：autoresearch/well_frozen1/reports/wf1_p1_killrule.{tsv,md}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_frozen1" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
L168, H = 42, 6
MAKER = 2.0 / 1e4
SEG_PER_YEAR = 365.0

# ── design_killrule.md 的凍結常數（不是可調參數）────────────────────────────────
N_NULL = 400
SEED = 20261008
H_MONTHS = 12          # §2 h：reading_days 最遠一格 12m
W_MIN = 3              # §2 w_min：18 個月參考窗內的最少不重疊視窗數
REF_MONTHS = 18        # §2 參考窗長度＝凍結窗長度
N_FLOOR = 20           # §2 可讀下限（PTT campaign S8 慣例）
T_CRIT = 1.645         # §4 單邊 95% 臨界值
S_PUB = 0.569          # §4 已發表的凍結窗讀數（wf1.tsv R2_maker）
# §3：已發表的 dev 逐年 Sharpe（wg2_read.md:51）。k 由它決定，不由新計算決定。
DEV_YEARLY_PUB = {2018: 0.82, 2019: -0.44, 2020: 0.57,
                  2021: 0.83, 2022: 0.14, 2023: 0.64, 2024: -0.04}


def sharpe(x, bpy=SEG_PER_YEAR) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(bpy)) if sd > 1e-12 else np.nan


# ── A. 載體與 pooled 對齊 ──────────────────────────────────────────────────────

def build_carrier():
    """R2_conviction 的 per-alt 訊號／前瞻報酬，加上 pooled ts 軸與閘門。

    回傳 (pooled_ts, rows, gate)：rows = [(row_idx, sig, fwd), …] 每個 alt 一筆，
    row_idx 是該 alt 的段在 pooled_ts 上的位置。gate 是 pooled_ts 上的閘門（只看 BTC）。
    """
    btc, eth = load_close("BTCUSDT", "4hour"), load_close("ETHUSDT", "4hour")
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()

    per_alt = []
    for a in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
        c = load_close(a, "4hour")
        c = c[c.index < DEV_END]
        arr = c.to_numpy()
        pi = np.arange(L168, len(arr) - H, H)
        idx = c.index[pi]
        x = (rb + re_).reindex(idx)
        s = -np.sign(np.nan_to_num(x.to_numpy(), nan=0.0))
        g = (rb.abs().reindex(idx) > 1.5 * sig_b.reindex(idx)).fillna(False).to_numpy()
        s = np.where(g, s, 0.0)
        fwd = arr[pi + H] / arr[pi] - 1.0
        d = pd.DataFrame({"ts": idx, "sig": s, "fwd": fwd}).dropna()
        per_alt.append(d)

    pooled_ts = np.unique(np.concatenate([d.ts.to_numpy() for d in per_alt]))
    rows = [(np.searchsorted(pooled_ts, d.ts.to_numpy()),
             d.sig.to_numpy(), d.fwd.to_numpy()) for d in per_alt]
    pts = pd.DatetimeIndex(pooled_ts)
    gate = (rb.abs().reindex(pts) > 1.5 * sig_b.reindex(pts)).fillna(False).to_numpy()
    return pts, rows, gate


def pooled_net(pooled_ts, rows, shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """等權籃子淨報酬（nanmean over alts）＋ 每段的絕對部位和。

    shift = 全籃子共用的 circular offset（換倉格數；所有 alt 同為 6 根 4h = 24h，
    所以同一個格數對每個 alt 都是同一段時間位移）。shift=0 即實測端。
    """
    T, A = len(pooled_ts), len(rows)
    net = np.full((T, A), np.nan)
    apos = np.zeros((T, A))
    for j, (ri, sig, fwd) in enumerate(rows):
        s = np.roll(sig, shift) if shift else sig
        prev = np.concatenate([[0.0], s[:-1]])
        net[ri, j] = s * fwd - np.abs(s - prev) * MAKER
        apos[ri, j] = np.abs(s)
    return np.nanmean(net, axis=1), apos.sum(axis=1)


def event_blocks(net: np.ndarray, is_event: np.ndarray) -> np.ndarray:
    """事件段報酬 u_j：把每個段的 net 歸給「≤ 它的最後一個事件段」後加總。

    Σu = Σnet（第一個事件段之前的段除外，那些恆為 0）——出場成本落在事件之後的
    空手段，被歸回該事件，一分不漏也不重複。
    """
    ev = np.flatnonzero(is_event)
    if len(ev) == 0:
        return np.zeros(0)
    grp = np.searchsorted(ev, np.arange(len(net)), side="right") - 1
    m = grp >= 0
    # 有覆蓋力的斷言（HH-461 LOW-1）：`Σu ≡ Σnet[m]` 由 bincount 的建構方式保證，所以
    # 它只能否決別的候選歸集法、稽核不了這一支。真正要釘住的不變量是「分組對
    # [第一個事件, T) 恰好是一次分割」——漏段或重複都會讓這一行當掉。
    assert int(m.sum()) == len(net) - int(ev[0]), "歸集沒有覆蓋第一個事件之後的每一段"
    assert abs(float(np.nansum(net[~m]))) < 1e-12, "第一個事件之前的段帶了非零 net"
    return np.bincount(grp[m], weights=np.nan_to_num(net[m]), minlength=len(ev))


def win_sharpe(u: np.ndarray, n: int, e_yr: float) -> np.ndarray:
    """長度 n 個事件段的 rolling 視窗 Sharpe，以 √e_yr 年化。"""
    s = pd.Series(u)
    return (s.rolling(n).mean() / s.rolling(n).std(ddof=1) * np.sqrt(e_yr)).dropna().to_numpy()


def derive_k() -> int:
    """§3：已發表 dev 逐年序列中沒有連續 j 個負值的最小 j。"""
    run = longest = 0
    for y in sorted(DEV_YEARLY_PUB):
        run = run + 1 if DEV_YEARLY_PUB[y] < 0 else 0
        longest = max(longest, run)
    return longest + 1


def kill_events(fails: list[bool], k: int) -> int:
    """連續 k 個不重疊視窗全 FAIL 的次數（每一段連續 FAIL 只算一次 kill）。"""
    out, run = 0, 0
    for f in fails:
        run = run + 1 if f else 0
        if run == k:
            out += 1
    return out


def main() -> None:
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pooled_ts, rows, gate = build_carrier()
    net, apos = pooled_net(pooled_ts, rows)

    # ── A. 儀器事實 ───────────────────────────────────────────────────────────
    span_days = (pooled_ts[-1] - pooled_ts[0]).days
    span_months = span_days / 365.25 * 12.0
    n_ev = int(gate.sum())
    e = n_ev / span_months                      # 事件段／月
    e_yr = e * 12.0                             # 事件段／年
    u = event_blocks(net, gate)

    # 儀器恆等式：段口徑 √365 的全 dev Sharpe 必須對上 wg2_a2.tsv 的 0.46
    s_calendar = sharpe(net[~np.isnan(net)])
    s_event = sharpe(u, bpy=e_yr)
    sum_gap = abs(np.nansum(net) - u.sum())
    # 閘門 vs「有任何 alt 持倉」兩種事件段定義的一致度
    agree = float((gate == (apos > 0)).mean())

    print(f"[A] pooled 段 {len(pooled_ts)}  {pooled_ts[0].date()} → {pooled_ts[-1].date()}"
          f"  span {span_months:.1f} 個月")
    print(f"    事件段 {n_ev}（{n_ev / len(pooled_ts) * 100:.1f}% 的段）"
          f"  e = {e:.2f}/月  e_yr = {e_yr:.1f}/年")
    print(f"    恆等式：Σu−Σnet = {sum_gap:.3e}   閘門≡有部位 {agree * 100:.2f}%")
    print(f"    全 dev Sharpe：段口徑√365 {s_calendar:.3f}（wg2_a2 已發表 0.460）"
          f" / 事件段口徑√e_yr {s_event:.3f}")

    # ── B. 代入凍結規則得 N、k ────────────────────────────────────────────────
    k = derive_k()
    cap_delay = H_MONTHS * e / k
    cap_stab = REF_MONTHS * e / W_MIN
    n_star = min(cap_delay, cap_stab)
    N = int(np.floor(n_star / 10.0) * 10)
    feasible = N >= N_FLOOR
    print(f"\n[B] k = {k}（已發表逐年序列：負值互不相鄰）")
    print(f"    延遲上限 h·e/k = {cap_delay:.1f}   穩定性上限 18·e/w_min = {cap_stab:.1f}"
          f"   N* = {n_star:.1f} → N = {N}  ({'可行' if feasible else '不可行'})")
    if not feasible:
        raise SystemExit(f"N = {N} < {N_FLOOR}：可讀下限與偵測延遲上限互斥，不交付門檻")
    print(f"    一個視窗 ≈ {N / e:.1f} 個月；k 個視窗 ≈ {k * N / e:.1f} 個月後第一次可 kill")

    # ── C. 同視窗長度的 shift null ───────────────────────────────────────────
    t_stat = S_PUB / np.sqrt(e_yr) * np.sqrt(N)
    tail = "p95" if t_stat >= T_CRIT else "p05"
    print(f"\n[C] 可行性測試 t(N) = {S_PUB}/√{e_yr:.1f}·√{N} = {t_stat:.3f}"
          f" {'≥' if t_stat >= T_CRIT else '<'} {T_CRIT} → 門檻取 {tail}")

    # offset 必須小於**最短** alt 的陣列長度：np.roll 作用在各 alt 自己的陣列上，
    # shift > len 時取模 ⇒ 每個 alt 的有效位移各不相同 ⇒ 退化成 31ee40a 要廢除的
    # per-alt offset（HH-461 HIGH-1：原本 306/400 抽是這樣壞掉的）。
    min_alt_len = min(len(sig) for _, sig, _ in rows)
    offs = rng.integers(50, min_alt_len - 50, size=N_NULL)
    assert offs.max() < min_alt_len, "offset 超過最短 alt 長度，np.roll 取模會退化成 per-alt offset"
    pool, null_ev, dropped = [], [], 0
    for off in offs:
        nnet, napos = pooled_net(pooled_ts, rows, shift=int(off))
        nev = napos > 0
        nu = event_blocks(nnet, nev)
        if len(nu) <= N:
            dropped += 1
            continue
        null_ev.append(int(nev.sum()))
        pool.append(win_sharpe(nu, N, e_yr))
    null = np.concatenate(pool)
    ev_density = float(np.mean(null_ev)) / n_ev
    print(f"    offset ∈ [50, {min_alt_len - 50})（最短 alt {min_alt_len} 格）"
          f"  丟棄複本 {dropped}")
    print(f"    null 複本平均事件段 {np.mean(null_ev):.1f} vs 實測端 {n_ev}"
          f"（{ev_density:.2f}×；circular wrap 的尾段對每個 alt 落在不同時刻，密度必然上升）")
    q = {p: float(np.quantile(null, p / 100.0)) for p in (5, 25, 50, 75, 95)}
    real_roll = win_sharpe(u, N, e_yr)
    print(f"    null：{N_NULL} 抽 → {len(null)} 個長度 {N} 的視窗"
          f"  p05 {q[5]:+.3f}  中位 {q[50]:+.3f}  p95 {q[95]:+.3f}")
    print(f"    實測 rolling（{len(real_roll)} 個重疊視窗）："
          f"min {real_roll.min():+.3f}  p05 {np.quantile(real_roll, .05):+.3f}"
          f"  中位 {np.median(real_roll):+.3f}  max {real_roll.max():+.3f}")

    q_raw = q[5] if tail == "p05" else q[95]
    # 回放與交付用**同一個數**：交付給 ForwardLedger 的是取整後的值，所以門檻的
    # 稽核也必須用它，否則報告文字與程式用的數不是同一個（HH-461 LOW-3）。
    thr = round(q_raw, 1)

    # ── D. dev 回放：不重疊視窗 + k 連續 ──────────────────────────────────────
    ev_ts = pooled_ts[np.flatnonzero(gate)]
    wins, fails = [], []
    for a in range(0, len(u) - N + 1, N):
        blk = u[a:a + N]
        s_w = float(blk.mean() / blk.std(ddof=1) * np.sqrt(e_yr))
        fails.append(s_w < thr)
        wins.append({"window": len(wins) + 1,
                     "from": str(ev_ts[a].date()), "to": str(ev_ts[a + N - 1].date()),
                     "sharpe_ev": round(s_w, 3), "verdict": "FAIL" if fails[-1] else "PASS"})
    n_kill = kill_events(fails, k)
    print(f"\n[D] dev 回放：{len(wins)} 個不重疊視窗（門檻 {thr:+.1f}，null {tail} 原值 {q_raw:+.3f}）"
          f"  FAIL {sum(fails)}  kill（連續 {k}） {n_kill}")
    print(pd.DataFrame(wins).to_string(index=False))

    # 逐年對照：把已發表的年曆序列換算成同一個事件段統計量
    yr_rows = []
    for y in sorted(DEV_YEARLY_PUB):
        m = (ev_ts >= pd.Timestamp(f"{y}-01-01")) & (ev_ts < pd.Timestamp(f"{y + 1}-01-01"))
        bu = u[m]
        yr_rows.append({"year": y, "n_event": int(m.sum()),
                        "sharpe_ev": round(float(bu.mean() / bu.std(ddof=1) * np.sqrt(e_yr)), 3)
                        if m.sum() > 2 else np.nan,
                        "sharpe_pub_calendar": DEV_YEARLY_PUB[y]})
    print("\n[D2] 逐年：事件段口徑 vs 已發表年曆口徑")
    print(pd.DataFrame(yr_rows).to_string(index=False))

    # D3. 相位穩健性：不重疊視窗的切點是任意的，換起點誤殺次數會不會變？
    phases = []
    for p in range(N):
        pf = []
        for a in range(p, len(u) - N + 1, N):
            blk = u[a:a + N]
            pf.append(float(blk.mean() / blk.std(ddof=1) * np.sqrt(e_yr)) < thr)
        phases.append({"phase": p, "n_win": len(pf), "fails": sum(pf),
                       "kills": kill_events(pf, k)})
    ph = pd.DataFrame(phases)
    print(f"\n[D3] 相位穩健性（{N} 個起點）：FAIL 總計 {ph.fails.sum()}"
          f"（最差相位 {ph.fails.max()}）  kill 總計 {ph.kills.sum()}"
          f"（最差相位 {ph.kills.max()}）")

    # D4. 分位數本身的抽樣不確定度：對 null 複本做**複本層（cluster）bootstrap**
    # ——重抽的單位是整個複本、不是視窗（同一複本內的視窗高度重疊、不獨立）。
    boot = []
    for _ in range(400):
        pick = rng.integers(0, len(pool), size=len(pool))
        boot.append(np.quantile(np.concatenate([pool[i] for i in pick]),
                                0.05 if tail == "p05" else 0.95))
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    print(f"[D4] null {tail} = {q_raw:+.3f} 的 cluster bootstrap 95% 區間"
          f" [{lo:+.3f}, {hi:+.3f}] → 刻度只支撐小數第 1 位，交付值取 {thr:+.1f}")

    facts = pd.DataFrame([
        ("n_pooled_seg", len(pooled_ts)), ("span_months", round(span_months, 1)),
        ("n_event_seg", n_ev), ("event_frac", round(n_ev / len(pooled_ts), 4)),
        ("e_per_month", round(e, 3)), ("e_per_year", round(e_yr, 2)),
        ("identity_sum_u_minus_net", f"{sum_gap:.3e}"),
        ("gate_eq_haspos_frac", round(agree, 4)),
        ("sharpe_fulldev_calendar365", round(s_calendar, 4)),
        ("sharpe_fulldev_event", round(s_event, 4)),
        ("k", k), ("cap_delay", round(cap_delay, 2)), ("cap_stability", round(cap_stab, 2)),
        ("N", N), ("window_months", round(N / e, 2)), ("kill_months", round(k * N / e, 2)),
        ("t_stat", round(float(t_stat), 4)), ("threshold_tail", tail),
        ("n_null_draws", N_NULL), ("n_null_windows", len(null)),
        ("null_offset_hi", int(min_alt_len - 50)), ("null_dropped_draws", dropped),
        ("null_event_seg_mean", round(float(np.mean(null_ev)), 1)),
        ("null_event_density_vs_real", round(ev_density, 3)),
        ("null_p05", round(q[5], 4)), ("null_p25", round(q[25], 4)),
        ("null_p50", round(q[50], 4)), ("null_p75", round(q[75], 4)),
        ("null_p95", round(q[95], 4)),
        ("null_tail_raw", round(q_raw, 4)),
        ("threshold", thr),
        ("real_roll_n", len(real_roll)), ("real_roll_min", round(float(real_roll.min()), 4)),
        ("real_roll_p50", round(float(np.median(real_roll)), 4)),
        ("real_roll_max", round(float(real_roll.max()), 4)),
        ("real_roll_p05", round(float(np.quantile(real_roll, .05)), 4)),
        ("dev_windows", len(wins)), ("dev_fails", int(sum(fails))), ("dev_kills", n_kill),
        ("phase_fails_total", int(ph.fails.sum())), ("phase_fails_worst", int(ph.fails.max())),
        ("phase_kills_total", int(ph.kills.sum())), ("phase_kills_worst", int(ph.kills.max())),
        ("null_tail_boot_lo", round(lo, 4)), ("null_tail_boot_hi", round(hi, 4)),
        ("real_roll_margin_to_threshold", round(float(real_roll.min()) - thr, 4)),
    ], columns=["key", "value"])
    facts.to_csv(REP / "wf1_p1_killrule.tsv", sep="\t", index=False)
    ph.to_csv(REP / "wf1_p1_killrule_phase.tsv", sep="\t", index=False)
    pd.DataFrame(wins).to_csv(REP / "wf1_p1_killrule_windows.tsv", sep="\t", index=False)
    pd.DataFrame(yr_rows).to_csv(REP / "wf1_p1_killrule_yearly.tsv", sep="\t", index=False)
    print(f"\n寫出 {REP}/wf1_p1_killrule{{,_windows,_yearly}}.tsv")


if __name__ == "__main__":
    main()
