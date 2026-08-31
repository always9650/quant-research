"""well_gen2 — 升格輪：A1 八臂交互消融（C3+C1 疊 W1 完整載體）+ A2 lead-lag 經濟化
（spec: autoresearch/well_gen2/PROMPT_well_gen2.md，P-WG2-1..5 凍結，commit 818be1a）。

窗口紀律：dev < 2024-12-11、零 frozen 接觸。會計同 wg1（4H、段=6 bars、maker 2bps×|Δpos|、
段年化 √365、等權 basket）。組合語意 pos = sig168 × 1[agree] × 1[keep_meta] × vol_size。
wg1 瑕疵修正：C1 特徵 σ* 改 per-fold train-window；overlay σ* 維持 W1 凍結配方（dev 中位）。
含 keep 的臂只在 meta 可定義窗（2021+）有讀數 → 消融主表統一取 2021–2024 共同窗，
非 meta 臂另報全 dev 欄。

執行：uv run python tools/well_gen/wg2_run.py
輸出：autoresearch/well_gen1/../well_gen2/reports/wg2_{a1,a2}.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_gen2" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
META_START = pd.Timestamp("2021-01-01")
L168, L720, H = 42, 180, 6
MAKER, TAKER = 2.0 / 1e4, 7.0 / 1e4
SEG_PER_YEAR = 365.0
RNG = np.random.default_rng(20260831)
N_NULL = 20
FEATS = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"]
FOLDS = [2021, 2022, 2023, 2024]


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(SEG_PER_YEAR)) if sd > 1e-12 else np.nan


def build_segments() -> pd.DataFrame:
    """同 wg1 段表 + sigma_t（供 per-fold σ*）+ vol_size（W1 凍結配方，dev 中位 σ*）。"""
    rows, sig_series = [], {}
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        c = c[c.index < DEV_END]
        arr = c.to_numpy()
        n = len(arr)
        if n <= L720 + H:
            continue
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        sigma_star_dev = float(np.nanmedian(sigma[~np.isnan(sigma)]))
        reb = np.arange(L720, n - H, H)
        sig1 = np.sign(arr[reb] - arr[reb - L168])
        sig7 = np.sign(arr[reb] - arr[reb - L720])
        seg_fwd = arr[reb + H] / arr[reb] - 1.0
        mom = np.abs(np.log(arr[reb] / arr[reb - L168])) / (sigma[reb] * np.sqrt(L168))
        r6 = np.log(arr[reb] / arr[reb - H]) / (sigma[reb] * np.sqrt(H))
        flip = np.zeros(len(reb))
        age = 0
        for i in range(len(reb)):
            age = 0 if (i > 0 and sig1[i] != sig1[i - 1]) else age + 1
            flip[i] = age
        ts = c.index[reb]
        sig_series[s] = pd.Series(sig1, index=ts)
        rows.append(pd.DataFrame({
            "sym": s, "ts": ts, "sig1": sig1, "sig7": sig7,
            "seg_fwd": seg_fwd, "sigma_t": sigma[reb],
            "vol_size": np.clip(sigma_star_dev / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5),
            "mom_strength": mom, "trend_r6": sig1 * r6, "flip_age": np.log1p(flip),
        }))
    df = pd.concat(rows, ignore_index=True)
    panel = pd.DataFrame(sig_series).sort_index().ffill()
    aligned = panel.reindex(df.ts.unique()).ffill()
    breadth = []
    for _, r in df.iterrows():
        row = aligned.loc[r.ts]
        others = row.drop(labels=[r.sym]).dropna()
        breadth.append(float((others == r.sig1).mean()) if len(others) else np.nan)
    df["breadth"] = breadth
    df["seg_net_sign"] = df.sig1 * df.seg_fwd  # label 用（sign-only、成本另算於臂內）
    return df.dropna(subset=["sigma_t", "mom_strength", "trend_r6", "breadth", "vol_size"])


def fit_keep(df: pd.DataFrame) -> pd.DataFrame:
    """meta-abstain：walk-forward 年折，σ* per train window；回傳 keep 欄（2021+ 才定義）。"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = df[df.sig1 != 0].copy()
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["y"] = ((d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER) > 0).astype(int)
    d["keep"] = np.nan
    for yr in FOLDS:
        tr_m = d.ts < pd.Timestamp(f"{yr}-01-01")
        te_m = (d.ts >= pd.Timestamp(f"{yr}-01-01")) & (d.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        sstar = d[tr_m].groupby("sym").sigma_t.median()
        for part in (tr_m, te_m):
            d.loc[part, "sigma_ratio"] = d.loc[part, "sigma_t"] / d.loc[part, "sym"].map(sstar)
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, FEATS], d.loc[tr_m, "y"])
        tau = float(np.quantile(m.predict_proba(d.loc[tr_m, FEATS])[:, 1], 0.2))
        d.loc[te_m, "keep"] = (m.predict_proba(d.loc[te_m, FEATS])[:, 1] >= tau).astype(float)
    return df.merge(d[["sym", "ts", "keep"]], on=["sym", "ts"], how="left")


def arm_net(d: pd.DataFrame, use_size: bool, use_agree: bool, use_keep: bool):
    pos = d.sig1.to_numpy().astype(float).copy()
    if use_agree:
        pos = np.where(d.sig1 == d.sig7, pos, 0.0)
    if use_keep:
        pos = pos * np.nan_to_num(d.keep.to_numpy(), nan=1.0)  # meta 未定義窗不棄權
    if use_size:
        pos = pos * d.vol_size.to_numpy()
    prev = d.assign(pos=pos).groupby("sym").pos.shift(1).fillna(0.0).to_numpy()
    net = pd.Series(pos * d.seg_fwd.to_numpy() - np.abs(pos - prev) * MAKER, index=d.index)
    return net, pos


def run_a1(df: pd.DataFrame):
    d = fit_keep(df)
    arms = {
        "1_base": (False, False, False), "2_overlay": (True, False, False),
        "3_agree": (False, True, False), "4_abstain": (False, False, True),
        "5_ov+agree": (True, True, False), "6_ov+abstain": (True, False, True),
        "7_agree+abstain": (False, True, True), "8_full": (True, True, True),
    }
    meta_m = d.ts >= META_START
    rows, net_cache = [], {}
    for name, (sz, ag, kp) in arms.items():
        net, pos = arm_net(d, sz, ag, kp)
        net_cache[name] = net
        dd = d.assign(net=net, pos=pos)
        b_meta = dd[meta_m].groupby("ts").net.mean()
        b_full = dd.groupby("ts").net.mean()
        expo = float((dd[meta_m].pos != 0).mean())
        rows.append({"arm": name,
                     "sharpe_2021_24": round(sharpe(b_meta), 3),
                     "ann_2021_24_pct": round(float(b_meta.mean() * SEG_PER_YEAR * 100), 1),
                     "sharpe_fulldev": round(sharpe(b_full), 3) if not kp else np.nan,
                     "active_frac_2021_24": round(expo, 3)})
    out = pd.DataFrame(rows)

    s = {r["arm"]: r["sharpe_2021_24"] for r in rows}
    # G-A1b null：overlay 載體上 shifted sig720 ×20（2021+ 窗）
    null5 = []
    for _ in range(N_NULL):
        parts = []
        for _, g in d.groupby("sym"):
            off = int(RNG.integers(30, len(g) - 30))
            g2 = g.assign(sig7=np.roll(g.sig7.to_numpy(), off))
            parts.append(g2.assign(net=arm_net(g2, True, True, False)[0].to_numpy()))
        pp = pd.concat(parts)
        null5.append(sharpe(pp[pp.ts >= META_START].groupby("ts").net.mean()))
    p95_5 = float(np.quantile(null5, 0.95))
    # G-A1c null：臂5 上 permuted keep ×20（folds 內）
    d5 = d.assign(net5=net_cache["5_ov+agree"])
    null_dc, delta_folds = [], []
    for yr in FOLDS:
        m = (d.ts >= pd.Timestamp(f"{yr}-01-01")) & (d.ts < pd.Timestamp(f"{yr + 1}-01-01"))
        s8 = sharpe(d.assign(net=net_cache["8_full"])[m].groupby("ts").net.mean())
        s5 = sharpe(d5[m].groupby("ts").net5.mean())
        delta_folds.append({"fold": yr, "s5": round(s5, 3), "s8": round(s8, 3),
                            "delta": round(s8 - s5, 3)})
    for _ in range(N_NULL):
        dk = d.copy()
        for yr in FOLDS:
            m = (dk.ts >= pd.Timestamp(f"{yr}-01-01")) & (dk.ts < pd.Timestamp(f"{yr + 1}-01-01"))
            dk.loc[m, "keep"] = RNG.permutation(dk.loc[m, "keep"].to_numpy())
        net = arm_net(dk, True, True, True)[0]
        null_dc.append(sharpe(dk.assign(net=net)[meta_m].groupby("ts").net.mean()) - s["5_ov+agree"])
    p95_c = float(np.quantile(null_dc, 0.95))
    d_pool = s["8_full"] - s["5_ov+agree"]
    wins = sum(r["delta"] > 0 for r in delta_folds)

    ga1a = (s["8_full"] > s["2_overlay"]) and (s["8_full"] > max(s["5_ov+agree"], s["6_ov+abstain"]))
    ga1b = (s["5_ov+agree"] > s["2_overlay"]) and (s["5_ov+agree"] > p95_5)
    ga1c = (wins >= 3) and (d_pool > p95_c)
    extra = pd.DataFrame(delta_folds + [
        {"fold": "GATE_A1a(full>overlay & >max(5,6))", "s5": np.nan, "s8": np.nan,
         "delta": "PASS" if ga1a else "FAIL"},
        {"fold": f"GATE_A1b(5>2 & 5>{p95_5:.3f})", "s5": s["2_overlay"], "s8": s["5_ov+agree"],
         "delta": "PASS" if ga1b else "FAIL"},
        {"fold": f"GATE_A1c(wins{wins}/4 & {d_pool:+.3f}>{p95_c:+.3f})", "s5": np.nan, "s8": np.nan,
         "delta": "PASS" if ga1c else "FAIL"},
    ])
    pd.concat([out, extra.rename(columns={"fold": "arm", "s5": "sharpe_2021_24",
                                          "s8": "ann_2021_24_pct", "delta": "sharpe_fulldev"})],
              ignore_index=True).to_csv(REP / "wg2_a1.tsv", sep="\t", index=False)
    print("[A1 八臂消融]"); print(out.to_string(index=False))
    print(pd.DataFrame(delta_folds).to_string(index=False))
    print(f"  G-A1a={'PASS' if ga1a else 'FAIL'}  G-A1b={'PASS' if ga1b else 'FAIL'} "
          f"(null_p95={p95_5:.3f})  G-A1c={'PASS' if ga1c else 'FAIL'} "
          f"(Δ={d_pool:+.3f} null_p95={p95_c:+.3f})")
    return ga1a, ga1b, ga1c


def run_a2():
    btc = load_close("BTCUSDT", "4hour");  btc = btc[btc.index < DEV_END]
    eth = load_close("ETHUSDT", "4hour");  eth = eth[eth.index < DEV_END]
    rb = np.log(btc).diff()
    re_ = np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    alts = [s for s in UNIVERSE9 if s != "BTCUSDT"]
    rows = []
    for arm, conv in [("R1_always", False), ("R2_conviction", True)]:
        for cost_tag, cost in [("maker2", MAKER), ("taker7", TAKER)]:
            parts, turns = [], []
            for a in alts:
                c = load_close(a, "4hour");  c = c[c.index < DEV_END]
                arr = c.to_numpy()
                pi = np.arange(L168, len(arr) - H, H)
                idx = c.index[pi]
                x = (rb + re_).reindex(idx)
                s = -np.sign(np.nan_to_num(x.to_numpy(), nan=0.0))
                if conv:
                    gate = (rb.abs().reindex(idx) > 1.5 * sig_b.reindex(idx)).fillna(False).to_numpy()
                    s = np.where(gate, s, 0.0)
                fwd = arr[pi + H] / arr[pi] - 1.0
                prev = np.concatenate([[0.0], s[:-1]])
                net = s * fwd - np.abs(s - prev) * cost
                turns.append(float(np.abs(s - prev).mean()))
                parts.append(pd.DataFrame({"ts": idx, "sig": s, "fwd": fwd, "net": net}).dropna())
            pp = pd.concat(parts)
            b = pp.groupby("ts").net.mean()
            # null：per-alt circular shift signal（重算換手與淨額；僅 maker 主讀跑）
            p95 = np.nan
            if cost_tag == "maker2":
                nulls = []
                for _ in range(N_NULL):
                    ps = []
                    for g in parts:
                        off = int(RNG.integers(50, len(g) - 50))
                        sn = np.roll(g.sig.to_numpy(), off)
                        pn = np.concatenate([[0.0], sn[:-1]])
                        ps.append(pd.DataFrame({"ts": g.ts,
                                                "net": sn * g.fwd.to_numpy() - np.abs(sn - pn) * cost}))
                    nulls.append(sharpe(pd.concat(ps).groupby("ts").net.mean()))
                p95 = float(np.quantile(nulls, 0.95))
            rows.append({"arm": arm, "cost": cost_tag, "sharpe": round(sharpe(b), 3),
                         "ann_pct": round(float(b.mean() * SEG_PER_YEAR * 100), 1),
                         "turnover_per_seg": round(float(np.mean(turns)), 3),
                         "null_p95": round(p95, 3) if p95 == p95 else np.nan,
                         "gate": ("PASS" if (sharpe(b) > 0 and p95 == p95 and sharpe(b) > p95)
                                  else "fail") if cost_tag == "maker2" else ""})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg2_a2.tsv", sep="\t", index=False)
    print("\n[A2 lead-lag 經濟化]"); print(out.to_string(index=False))
    return bool((out.gate == "PASS").any())


def main():
    REP.mkdir(parents=True, exist_ok=True)
    df = build_segments()
    print(f"segments: {len(df)} rows, {df.ts.min().date()} → {df.ts.max().date()}")
    a, b, c = run_a1(df)
    e = run_a2()
    print(f"\n=== well_gen2: G-A1a={'PASS' if a else 'FAIL'} G-A1b={'PASS' if b else 'FAIL'} "
          f"G-A1c={'PASS' if c else 'FAIL'} G-A2={'PASS' if e else 'FAIL'} ===")


if __name__ == "__main__":
    main()
