"""well_gen1 — 北極星新井生成第一輪：C1 meta-abstain-W1 / C2 lead-lag / C3 ms-agree
（spec: autoresearch/well_gen1/PROMPT_well_gen1.md，P-WG-1..4 凍結，commit 9bac7a3）。

窗口紀律：所有讀數 dev < 2024-12-11（final_oos.OOS_START）；零 frozen 接觸。
共通口徑：crypto universe9 4H、maker 2bps per-side × |Δpos|、段 = 24h（6 bars）、
段年化 √365（每日一段）；basket = 等權跨 symbol（依時點在場者）。

C1/C3 載體 = sign-only TSMOM（W1 的 rule 核心，不含 vol overlay——label 潔淨度優先；
C3 另報 overlay 口徑）。段淨報酬 = pos_t·(P_{t+6}/P_t − 1) − |Δpos|·maker。

執行：uv run python tools/well_gen/wg1_run.py
輸出：autoresearch/well_gen1/reports/wg1_{c1,c2,c3}.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REP = ROOT / "autoresearch" / "well_gen1" / "reports"
DEV_END = pd.Timestamp("2024-12-11")
L168, L720, H = 42, 180, 6
MAKER = 2.0 / 1e4
SEG_PER_YEAR = 365.0
RNG = np.random.default_rng(20260831)
N_NULL = 20


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(SEG_PER_YEAR)) if sd > 1e-12 else np.nan


def build_segments(warmup: int) -> pd.DataFrame:
    """per-symbol rebalance 段表（dev only）：sig168/sig720、特徵、段淨報酬。"""
    rows = []
    sig_series = {}
    for s in UNIVERSE9:
        c = load_close(s, "4hour")
        c = c[c.index < DEV_END]
        arr = c.to_numpy()
        n = len(arr)
        if n <= warmup + H:
            continue
        r1 = pd.Series(np.log(arr)).diff()
        sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
        sigma_star = float(np.nanmedian(sigma[~np.isnan(sigma)]))
        reb = np.arange(warmup, n - H, H)
        sig1 = np.sign(arr[reb] - arr[reb - L168])
        sig7 = np.sign(arr[reb] - arr[reb - L720])
        prev1 = np.concatenate([[0.0], sig1[:-1]])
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
            "sym": s, "ts": ts, "sig1": sig1, "sig7": sig7, "prev1": prev1,
            "seg_fwd": seg_fwd, "sigma_ratio": sigma[reb] / sigma_star,
            "mom_strength": mom, "trend_r6": sig1 * r6, "flip_age": np.log1p(flip),
        }))
    df = pd.concat(rows, ignore_index=True)
    # 廣度：同時點其他 symbol 的 sig1 同號比例（union 時戳 ffill 對齊）
    panel = pd.DataFrame(sig_series).sort_index().ffill()
    aligned = panel.reindex(df.ts.unique()).ffill()
    breadth = []
    for _, r in df.iterrows():
        row = aligned.loc[r.ts]
        others = row.drop(labels=[r.sym]).dropna()
        breadth.append(float((others == r.sig1).mean()) if len(others) else np.nan)
    df["breadth"] = breadth
    df["seg_net"] = df.sig1 * df.seg_fwd - np.abs(df.sig1 - df.prev1) * MAKER
    return df.dropna(subset=["sigma_ratio", "mom_strength", "trend_r6", "breadth"])


def basket_sharpe(df: pd.DataFrame, col: str = "seg_net") -> float:
    return sharpe(df.groupby("ts")[col].mean().to_numpy())


# ───────────────────────── C1 meta-abstain-W1 ─────────────────────────
def run_c1(df: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    feats = ["sigma_ratio", "mom_strength", "trend_r6", "breadth", "flip_age"]
    df = df[df.sig1 != 0].copy()
    df["y"] = (df.seg_net > 0).astype(int)
    folds = [2021, 2022, 2023, 2024]
    rows, test_parts = [], []
    for yr in folds:
        tr = df[df.ts < pd.Timestamp(f"{yr}-01-01")]
        te = df[(df.ts >= pd.Timestamp(f"{yr}-01-01")) & (df.ts < pd.Timestamp(f"{yr + 1}-01-01"))]
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(tr[feats], tr.y)
        from sklearn.metrics import roc_auc_score
        p_te = m.predict_proba(te[feats])[:, 1]
        tau = float(np.quantile(m.predict_proba(tr[feats])[:, 1], 0.2))
        te = te.assign(p=p_te, keep=p_te >= tau)
        te_abs = te.assign(seg_abs=np.where(te.keep, te.seg_net, 0.0))
        s_base, s_abs = basket_sharpe(te), basket_sharpe(te_abs, "seg_abs")
        rows.append({"fold": yr, "n_seg": len(te), "auc": round(roc_auc_score(te.y, p_te), 4),
                     "abstain_frac": round(1 - te.keep.mean(), 3),
                     "sharpe_base": round(s_base, 3), "sharpe_abstain": round(s_abs, 3),
                     "delta": round(s_abs - s_base, 3)})
        test_parts.append(te_abs)
    pooled = pd.concat(test_parts, ignore_index=True)
    d_pool = basket_sharpe(pooled, "seg_abs") - basket_sharpe(pooled)
    # null：每折內隨機棄權同比例 ×N_NULL
    null_d = []
    for _ in range(N_NULL):
        parts = []
        for yr, te in zip(folds, test_parts):
            keep = RNG.permutation(te.keep.to_numpy())
            parts.append(te.assign(seg_abs=np.where(keep, te.seg_net, 0.0)))
        pp = pd.concat(parts, ignore_index=True)
        null_d.append(basket_sharpe(pp, "seg_abs") - basket_sharpe(pp))
    p95 = float(np.quantile(null_d, 0.95))
    wins = sum(r["delta"] > 0 for r in rows)
    rows.append({"fold": "POOLED", "n_seg": len(pooled), "auc": np.nan,
                 "abstain_frac": round(1 - pooled.keep.mean(), 3),
                 "sharpe_base": round(basket_sharpe(pooled), 3),
                 "sharpe_abstain": round(basket_sharpe(pooled, "seg_abs"), 3),
                 "delta": round(d_pool, 3)})
    verdict = (wins >= 3) and (d_pool > p95)
    rows.append({"fold": "GATE", "n_seg": np.nan, "auc": np.nan, "abstain_frac": np.nan,
                 "sharpe_base": np.nan, "sharpe_abstain": round(p95, 3),
                 "delta": "PASS" if verdict else "FAIL"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg1_c1.tsv", sep="\t", index=False)
    print("[C1 meta-abstain]"); print(out.to_string(index=False))
    print(f"  fold-wins={wins}/4  pooled_delta={d_pool:+.3f}  null_p95={p95:+.3f}  -> "
          f"{'PASS' if verdict else 'FAIL'}")
    return verdict


# ───────────────────────── C2 lead-lag ─────────────────────────
def run_c2():
    btc = load_close("BTCUSDT", "4hour");  btc = btc[btc.index < DEV_END]
    eth = load_close("ETHUSDT", "4hour");  eth = eth[eth.index < DEV_END]
    rb = np.log(btc).diff()
    re_ = np.log(eth).diff()
    feats = {f"btc_lag{k}": rb.shift(k - 1) for k in range(1, 7)}
    feats["eth_lag1"] = re_
    alts = [s for s in UNIVERSE9 if s != "BTCUSDT"]
    frames = []
    for s in alts:
        c = load_close(s, "4hour");  c = c[c.index < DEV_END]
        lab = np.log(c).shift(-H) - np.log(c)          # fwd 6-bar
        d = pd.DataFrame({"label": lab, "sym": s})
        for k, v in feats.items():
            d[k] = v.reindex(c.index)
        frames.append(d.iloc[::H].dropna())            # 非重疊取樣
    pool = pd.concat(frames, ignore_index=False)
    rows = []
    from scipy.stats import spearmanr
    for k in feats:
        ic = float(spearmanr(pool[k], pool.label).statistic)
        signs = [np.sign(spearmanr(g[k], g.label).statistic) for _, g in pool.groupby("sym")]
        consist = int(max((np.array(signs) == 1).sum(), (np.array(signs) == -1).sum()))
        nulls = []
        for _ in range(24):
            sh = []
            for _, g in pool.groupby("sym"):
                off = int(RNG.integers(100, len(g) - 100))
                sh.append(pd.Series(np.roll(g.label.to_numpy(), off), index=g.index))
            lab_n = pd.concat(sh)
            nulls.append(abs(float(spearmanr(pool[k], lab_n.to_numpy()).statistic)))
        p95 = float(np.quantile(nulls, 0.95))
        rows.append({"feature": k, "pooled_ic": round(ic, 4), "abs_ic": round(abs(ic), 4),
                     "null_p95": round(p95, 4), "exceeds": bool(abs(ic) > p95),
                     "sign_consist": f"{consist}/8",
                     "gate": "PASS" if (abs(ic) > p95 and consist >= 6) else "fail"})
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg1_c2.tsv", sep="\t", index=False)
    print("\n[C2 lead-lag]"); print(out.to_string(index=False))
    verdict = bool((out.gate == "PASS").any())
    print(f"  -> {'PASS' if verdict else 'FAIL'} (n_pooled={len(pool)})")
    return verdict


# ───────────────────────── C3 ms-agree ─────────────────────────
def run_c3(df: pd.DataFrame):
    d = df.copy()
    d["pos_base"] = d.sig1
    d["pos_agree"] = np.where(d.sig1 == d.sig7, d.sig1, 0.0)
    for col in ("pos_base", "pos_agree"):
        prev = d.groupby("sym")[col].shift(1).fillna(0.0)
        d[f"net_{col}"] = d[col] * d.seg_fwd - (d[col] - prev).abs() * MAKER
    s_base = basket_sharpe(d, "net_pos_base")
    s_agree = basket_sharpe(d, "net_pos_agree")
    expo = float((d.pos_agree != 0).mean())
    s_agree_active = sharpe(d[d.pos_agree != 0].groupby("ts").net_pos_agree.mean().to_numpy())
    ann_base = float(d.groupby("ts").net_pos_base.mean().mean() * SEG_PER_YEAR * 100)
    ann_agree = float(d.groupby("ts").net_pos_agree.mean().mean() * SEG_PER_YEAR * 100)
    # null：per-symbol circular shift sig7 ×N_NULL
    null_s = []
    for _ in range(N_NULL):
        parts = []
        for _, g in d.groupby("sym"):
            off = int(RNG.integers(30, len(g) - 30))
            s7 = np.roll(g.sig7.to_numpy(), off)
            pos = np.where(g.sig1.to_numpy() == s7, g.sig1.to_numpy(), 0.0)
            prev = np.concatenate([[0.0], pos[:-1]])
            parts.append(pd.DataFrame({"ts": g.ts,
                                       "net": pos * g.seg_fwd.to_numpy() - np.abs(pos - prev) * MAKER}))
        pp = pd.concat(parts)
        null_s.append(sharpe(pp.groupby("ts").net.mean().to_numpy()))
    p95 = float(np.quantile(null_s, 0.95))
    verdict = (s_agree > s_base) and (s_agree > p95)
    rows = [
        {"metric": "sharpe_base_W1dev(sign-only)", "value": round(s_base, 3)},
        {"metric": "sharpe_agree", "value": round(s_agree, 3)},
        {"metric": "ann_base_pct / ann_agree_pct", "value": f"{ann_base:+.1f} / {ann_agree:+.1f}"},
        {"metric": "exposure_frac_agree", "value": round(expo, 3)},
        {"metric": "sharpe_agree_active_only", "value": round(s_agree_active, 3)},
        {"metric": "null_p95(shifted_sig720)", "value": round(p95, 3)},
        {"metric": "GATE(sharpe_agree>base AND >null_p95)", "value": "PASS" if verdict else "FAIL"},
        {"metric": "window", "value": f"dev {d.ts.min().date()}→{d.ts.max().date()} ({d.ts.nunique()} seg-days)"},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wg1_c3.tsv", sep="\t", index=False)
    print("\n[C3 ms-agree]"); print(out.to_string(index=False))
    return verdict


def main():
    REP.mkdir(parents=True, exist_ok=True)
    df = build_segments(warmup=L720)
    print(f"segments: {len(df)} rows, {df.ts.min().date()} → {df.ts.max().date()} (dev<{DEV_END.date()})")
    v1 = run_c1(df)
    v2 = run_c2()
    v3 = run_c3(df)
    print(f"\n=== well_gen1 gates: C1={'PASS' if v1 else 'FAIL'} "
          f"C2={'PASS' if v2 else 'FAIL'} C3={'PASS' if v3 else 'FAIL'} ===")


if __name__ == "__main__":
    main()
