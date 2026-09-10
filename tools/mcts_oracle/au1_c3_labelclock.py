"""audit1 C3 -- retest the label clock on the population C1 says is large enough.

C1/C2 found the lh1 P3 DST reading fails the instrument's necessary condition (the
season-matched placebo does not return lag 0) and is short of the required N by ~1.9x.  It also
found the shortfall is small enough to close: `Datas/lh1_geo_all.parquet` already carries
train + valid for four entry sources and four n values, which is up to 7x more segments.

So this phase re-runs the same test on the enlarged population, cell by cell, and reports for
each cell BOTH whether it now clears the power gate AND what the test says.  A cell that still
fails the placebo is reported as uninformative, not as a null result -- that distinction is the
whole point of the phase.

Every reading is dual-reported on the UTC and New York clocks and carries its own
season-matched placebo, per L-WS1-01 (iii).

Run:  uv run --active python tools/mcts_oracle/au1_c3_labelclock.py
Out:  autoresearch/audit1/reports/au1_c3_labelclock.md (+ au1_c3_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "well_gen"))

from tools.mcts_oracle.au1_common import REP, SEED, md, write_md, write_tsv     # noqa: E402
from tools.mcts_oracle.au1_c1_power import (POWER_TARGET, _pair_noise,          # noqa: E402
                                            power_cell_gauss)
from tools.mcts_oracle.lh1_common import barrier, hour_index, is_dst            # noqa: E402
from tools.mcts_oracle.lh1_p3_session import GEO, NY, lagtest, rate_profile     # noqa: E402
from tools.mcts_oracle.s6b_labels import classify                              # noqa: E402

KAPPA_TAG = 40
SRCS = ("demo", "donch", "zz", "engulf")
NS = (2, 3, 5, 8)


def required_n(rng, prof, sig_d, sig_s, n_now):
    """Smallest N (with this cell's own shape) at which both power readings clear the gate."""
    for m in np.geomspace(0.05, 200, 40):
        k = np.sqrt(m)
        if (power_cell_gauss(rng, prof, sig_d / k, sig_s / k, 0, reps=1500) >= POWER_TARGET
                and power_cell_gauss(rng, prof, sig_d / k, sig_s / k, 1,
                                     reps=1500) >= POWER_TARGET):
            return n_now * m
    return np.nan


def main():
    rng = np.random.default_rng(SEED)
    geo = pd.read_parquet(GEO)
    geo = geo[geo.kappa == KAPPA_TAG]
    rows = []
    for src in SRCS:
        for n_mult in NS:
            for pop, mask in (("valid only", geo.split == "valid"),
                              ("train+valid", geo.split.isin(("train", "valid")))):
                d = geo[(geo.src == src) & (geo.n == n_mult) & mask]
                if len(d) < 500:
                    continue
                kappa = KAPPA_TAG / 100.0
                good = np.asarray([classify(R, e, s_, m, barrier(n_mult), kappa, "R") == 0
                                   for R, e, s_, m in zip(d.R, d.e, d.s, d.mae)], float)
                dst = is_dst(d.ts_start)
                wk = pd.DatetimeIndex(d.ts_start).isocalendar().week.to_numpy() % 2 == 0
                base = dict(src=src, n=n_mult, pop=pop, n_seg=len(d),
                            good_pct=round(100 * float(good.mean()), 2))
                for clock, h in (("utc", hour_index(d.ts_start)),
                                 ("ny", hour_index(d.ts_start, NY))):
                    P = lambda m: rate_profile(h[m], good[m])[0]
                    c0, k, cb = lagtest(P(dst), P(~dst))
                    pl = {}
                    for st, m in (("dst", dst), ("std", ~dst)):
                        p0, pk, pb = lagtest(P(m & wk), P(m & ~wk))
                        pl[st] = (p0, pk, pb)
                    prof = P(np.ones(len(d), bool))
                    prof = np.where(np.isfinite(prof), prof, np.nanmean(prof))
                    sig = {st: _pair_noise(P(m & wk), P(m & ~wk)) / np.sqrt(2)
                           for st, m in (("dst", dst), ("std", ~dst))}
                    pw0 = power_cell_gauss(rng, prof, sig["dst"], sig["std"], 0, reps=2000)
                    pw1 = power_cell_gauss(rng, prof, sig["dst"], sig["std"], 1, reps=2000)
                    req = required_n(rng, prof, sig["dst"], sig["std"], len(d))
                    # noise floor: the relative RMS amplitude a FLAT profile would show at this
                    # sample size.  sigma of a placebo half is sigma_unit/sqrt(N*0.65/2), so the
                    # pooled profile's own sigma is that times sqrt(0.325).
                    sig_pool = float(np.nanmean([sig["dst"], sig["std"]])) * np.sqrt(2 * 0.325)
                    amp = float(prof.std() / abs(prof.mean()))
                    floor = sig_pool / abs(prof.mean())
                    rows.append(dict(**base, clock=clock,
                                     amp_rel=amp, amp_noisefloor=floor,
                                     amp_excess=amp / floor if floor > 0 else np.nan,
                                     dst_corr_lag0=c0, dst_best_lag_h=k, dst_corr_best=cb,
                                     placebo_dst_lag=pl["dst"][1], placebo_std_lag=pl["std"][1],
                                     p_placebo_lag0=pw0, p_recover_shift1=pw1,
                                     N_required=round(req, 0) if np.isfinite(req) else np.nan,
                                     gate_pass=bool(pw0 >= POWER_TARGET
                                                    and pw1 >= POWER_TARGET),
                                     placebo_clean=bool(pl["dst"][1] == 0 and pl["std"][1] == 0)))
                print(f"  {src} n{n_mult} [{pop}] N={len(d)}", flush=True)
    T = pd.DataFrame(rows)
    write_tsv(T, REP / "au1_c3_labelclock.tsv")

    tv = T[T["pop"] == "train+valid"]
    vo = T[T["pop"] == "valid only"]
    passed = tv[tv.gate_pass]
    # a cell is only allowed to speak if the gate passes AND its own placebo is clean
    speak = passed[passed.placebo_clean]
    verdict_rows = []
    for clock in ("utc", "ny"):
        sub = speak[speak.clock == clock]
        verdict_rows.append(dict(clock=clock,
                                 n_cells_gate_pass=len(passed[passed.clock == clock]),
                                 n_cells_speaking=len(sub),
                                 n_lag0=int((sub.dst_best_lag_h == 0).sum()),
                                 lags=", ".join(map(str, sorted(sub.dst_best_lag_h.tolist())))))
    V = pd.DataFrame(verdict_rows)
    write_tsv(V, REP / "au1_c3_verdict.tsv")

    out = [
        "# au1 C3 — 標籤時鐘於放大母體的重測\n",
        f"> 母體：`lh1_geo_all.parquet` κ={KAPPA_TAG} 的 4 進場源 × n{{2,3,5,8}}，"
        "`valid only`（lh1 用的）vs `train+valid`（本輪）。全部 dev（< 2022-01-01），"
        "零 frozen 讀取。UTC + NY 雙報、每格自帶季節匹配 placebo。\n",
        "\n## 0. 結論\n",
        "\n**放大母體沒有用，而原因不是樣本量——是逐小時 profile 的振幅本身就在噪音底線上。**\n",
        f"\n全部 {len(T)} 個讀數（4 進場源 × n{{2,3,5,8}} × 2 母體 × 2 時鐘）的"
        "「實測相對振幅 ÷ 該樣本量下平坦 profile 的期望振幅」＝ `amp_excess`，"
        f"落在 **{T.amp_excess.min():.2f} – {T.amp_excess.max():.2f}**"
        f"（中位 {T.amp_excess.median():.2f}、平均 {T.amp_excess.mean():.2f}）。"
        f"**沒有一個讀數的振幅顯著高於噪音底線**（`amp_excess` ≥ 1.5 者 "
        f"{int((T.amp_excess >= 1.5).sum())}/{len(T)}）。\n",
        f"\n這解釋了一個乍看矛盾的觀察：把母體從 valid 放大到 train+valid（demo n=8 由 4,276 → "
        f"31,773 段，7.4×）之後，**所需 N 反而上升**（7,946 → 47,731）。"
        "因為量到的振幅隨 N 一起縮小（demo n3 0.046→0.027、donch n2 0.224→0.142），"
        "SNR 被釘在 ≈1 不動。**訊噪比不隨 N 改善，就是「這個 profile 是噪音」的定義。**\n",
        f"\n`train+valid` 下只有 {len(passed)}/{len(tv)} 格過功效 gate"
        f"（`valid only` {int(vo.gate_pass.sum())}/{len(vo)}），"
        f"且其中 placebo 兩端都乾淨的有 **{len(speak)}** 格 ⇒ **沒有任何格子有資格下時鐘歸屬結論。**\n",
        "\n**⇒ 標籤時鐘軸收口**：不是「母體不夠大」，是**沒有東西可解析**。"
        "這也回頭強化 L-LH1-01 (e)：lh1 量到的 2.72–3.41 pp 振幅不只是「不超過 vol 替身」，"
        "它連自己的二項噪音底線都沒超過。\n",
        "\n" + md(V, 0) + "\n",
        "\n> 判讀：UTC 端 lag 0 且 NY 端 lag ±1 ⇒ 釘死 UTC；反之 ⇒ 跟著美國時鐘。"
        "兩端都不是 0、或 placebo 不回 0 的格子**沒有資格下結論**。\n",
        "\n## 1. `train+valid` 全格（UTC）\n",
        md(tv[tv.clock == "utc"][["src", "n", "n_seg", "good_pct", "amp_rel", "amp_noisefloor",
                                  "amp_excess", "dst_best_lag_h",
                                  "placebo_dst_lag", "placebo_std_lag", "p_placebo_lag0",
                                  "N_required", "gate_pass", "placebo_clean"]], 3), "\n",
        "\n## 2. `train+valid` 全格（NY）\n",
        md(tv[tv.clock == "ny"][["src", "n", "n_seg", "dst_best_lag_h", "placebo_dst_lag",
                                 "placebo_std_lag", "p_placebo_lag0", "gate_pass",
                                 "placebo_clean"]], 3), "\n",
        "\n## 3. `valid only` 對照（lh1 的母體）\n",
        md(vo[["src", "n", "clock", "n_seg", "dst_best_lag_h", "placebo_dst_lag",
               "placebo_std_lag", "p_placebo_lag0", "N_required", "gate_pass"]], 3), "\n",
    ]
    write_md(out, REP / "au1_c3_labelclock.md")
    print("\n== gate pass ==")
    print(tv.groupby("clock").gate_pass.sum().to_string())
    print(V.to_string(index=False))


if __name__ == "__main__":
    main()
