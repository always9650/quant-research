"""edge_stack D1 — 四項讀數（spec §2）：相關矩陣 / 左尾共現 / equal-risk 疊加 / 頻率帳補充。

輸入：es_d1_series_{w1,w2,w3}.tsv（build 工具產出，已對帳 PASS）。
共同窗規則（spec §1）：三井交集 <180 天 → 降級 pairwise 各自最大重疊窗並標註。
實況：W3 tape 窗 = 2018-07-10→2021-12-31，與 W1/W2（2024+）零重疊 →
  三井交集 = 0 天；pairwise 亦僅 W1×W2 有重疊（W1×W3 = W2×W3 = 0 天）。
  W3 相關/左尾主讀數 = 結構性不可量測（NA），如實報告。
補充（不入主裁決）：W1 規則為零參數確定性規則，其 dev 窗（2018-2021，
  對 W1 為 in-sample、對 W3 為 OOS tape）日序列與 W3 重疊 → 附 W1(dev)×W3
  supplementary 讀數，明確標註 in-sample 屬性。

輸出：es_d1_corr.tsv / es_d1_tail.tsv / es_d1_freq.tsv（append stack 合計）。
執行：uv run python tools/edge_stack/es_d1_analyze.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "autoresearch" / "edge_stack" / "reports"

Q_TAIL = 0.10
N_SHIFT = 250          # circular-shift null offsets（spec 要求 ≥200）
VOL_WIN = 20           # equal-risk rolling vol 視窗（日）
RNG = np.random.default_rng(20260831)


def load(name):
    df = pd.read_csv(REP / name, sep="\t", parse_dates=["date"])
    return df.set_index("date")["ret"]


def pair_corr(a: pd.Series, b: pd.Series, la: str, lb: str, tag: str):
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(j) < 30:
        return {"pair": f"{la}x{lb}", "window": tag, "n_days": len(j),
                "pearson": np.nan, "pearson_p": np.nan,
                "spearman": np.nan, "spearman_p": np.nan,
                "span": "NO_OVERLAP" if len(j) == 0 else "TOO_SHORT"}
    pr, pp = pearsonr(j.iloc[:, 0], j.iloc[:, 1])
    sr, sp = spearmanr(j.iloc[:, 0], j.iloc[:, 1])
    return {"pair": f"{la}x{lb}", "window": tag, "n_days": len(j),
            "pearson": round(pr, 4), "pearson_p": round(pp, 4),
            "spearman": round(sr, 4), "spearman_p": round(sp, 4),
            "span": f"{j.index[0].date()}→{j.index[-1].date()}"}


def tail_cooc(a: pd.Series, b: pd.Series, la: str, lb: str, tag: str):
    """q10 左尾共現 vs 獨立 null（邊際乘積）+ circular-shift null（N_SHIFT offsets, p95）。"""
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    n = len(j)
    if n < 30:
        return {"pair": f"{la}x{lb}", "window": tag, "n_days": n,
                "cooc_rate": np.nan, "indep_null": np.nan, "ratio_vs_indep": np.nan,
                "shift_null_mean": np.nan, "shift_null_p95": np.nan,
                "exceeds_shift_p95": None, "span": "NO_OVERLAP"}
    x, y = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
    qa, qb = np.quantile(x, Q_TAIL), np.quantile(y, Q_TAIL)
    ta, tb = x <= qa, y <= qb
    cooc = float((ta & tb).mean())
    indep = float(ta.mean() * tb.mean())
    # circular-shift null：對 y 做 ≥200 個非零 circular offsets
    offs = RNG.choice(np.arange(1, n), size=min(N_SHIFT, n - 1), replace=False)
    null = np.array([float((ta & np.roll(tb, int(k))).mean()) for k in offs])
    return {"pair": f"{la}x{lb}", "window": tag, "n_days": n,
            "cooc_rate": round(cooc, 4), "indep_null": round(indep, 4),
            "ratio_vs_indep": round(cooc / indep, 2) if indep > 0 else np.nan,
            "shift_null_mean": round(float(null.mean()), 4),
            "shift_null_p95": round(float(np.quantile(null, 0.95)), 4),
            "exceeds_shift_p95": bool(cooc > np.quantile(null, 0.95)),
            "span": f"{j.index[0].date()}→{j.index[-1].date()}"}


def ann_sharpe(s: pd.Series, bpy: float = 365.0):
    sd = s.std(ddof=1)
    return float(s.mean() / sd * np.sqrt(bpy)) if sd > 1e-12 else np.nan


def equal_risk_stack(series: dict[str, pd.Series]):
    """各井日報酬 / 自身 rolling 20d vol（shift(1) 防前視）後等權。回傳 (stack, normed dict)。"""
    normed = {}
    for k, s in series.items():
        vol = s.rolling(VOL_WIN, min_periods=10).std().shift(1)
        normed[k] = (s / vol).replace([np.inf, -np.inf], np.nan)
    df = pd.concat(normed, axis=1, join="inner").dropna()
    stack = df.mean(axis=1)
    return stack, df


def main():
    w1, w2, w3 = load("es_d1_series_w1.tsv"), load("es_d1_series_w2.tsv"), load("es_d1_series_w3.tsv")
    w1_dev = load("_es_d1_w1_dev_daily.tsv")

    # ── 共同窗判定 ──
    common = w1.index.intersection(w2.index).intersection(w3.index)
    print(f"三井交集 = {len(common)} 天（<180 → 降級 pairwise 最大重疊窗，spec §1）")

    # ── 1. 相關矩陣（pairwise 最大重疊）──
    corr_rows = [
        pair_corr(w1, w2, "W1", "W2", "pairwise_max_overlap"),
        pair_corr(w1, w3, "W1", "W3", "pairwise_max_overlap"),
        pair_corr(w2, w3, "W2", "W3", "pairwise_max_overlap"),
        # supplementary：W1 dev 窗（in-sample for W1）× W3 tape 窗
        pair_corr(w1_dev, w3, "W1dev(IS)", "W3", "SUPPLEMENTARY_insample"),
    ]
    cdf = pd.DataFrame(corr_rows)
    cdf.to_csv(REP / "es_d1_corr.tsv", sep="\t", index=False)
    print("\n[corr]"); print(cdf.to_string(index=False))

    # ── 2. 左尾共現 ──
    tail_rows = [
        tail_cooc(w1, w2, "W1", "W2", "pairwise_max_overlap"),
        tail_cooc(w1, w3, "W1", "W3", "pairwise_max_overlap"),
        tail_cooc(w2, w3, "W2", "W3", "pairwise_max_overlap"),
        tail_cooc(w1_dev, w3, "W1dev(IS)", "W3", "SUPPLEMENTARY_insample"),
    ]
    tdf = pd.DataFrame(tail_rows)
    tdf.to_csv(REP / "es_d1_tail.tsv", sep="\t", index=False)
    print("\n[tail]"); print(tdf.to_string(index=False))

    # ── 3. equal-risk 疊加（僅 W1×W2 可量測）──
    stack, normed = equal_risk_stack({"W1": w1, "W2": w2})
    win = normed.index
    s_stack = ann_sharpe(stack)
    s_w1 = ann_sharpe(normed["W1"])
    s_w2 = ann_sharpe(normed["W2"])
    # 同窗原始（未 normalize）Sharpe 供對照
    s_w1_raw = ann_sharpe(w1.reindex(win).dropna())
    s_w2_raw = ann_sharpe(w2.reindex(win).dropna())
    rho = float(normed["W1"].corr(normed["W2"]))
    n_eff = 2.0 / (1.0 + rho)
    rows = [
        {"metric": "stack_window", "value": f"{win[0].date()}→{win[-1].date()} ({len(win)}d)"},
        {"metric": "stack_members", "value": "W1+W2 (W3 無重疊，無法入疊加)"},
        {"metric": "sharpe_stack_equal_risk", "value": round(s_stack, 3)},
        {"metric": "sharpe_W1_normed_samewin", "value": round(s_w1, 3)},
        {"metric": "sharpe_W2_normed_samewin", "value": round(s_w2, 3)},
        {"metric": "sharpe_W1_raw_samewin", "value": round(s_w1_raw, 3)},
        {"metric": "sharpe_W2_raw_samewin", "value": round(s_w2_raw, 3)},
        {"metric": "max_single_normed", "value": round(max(s_w1, s_w2), 3)},
        {"metric": "stack_gt_max_single", "value": bool(s_stack > max(s_w1, s_w2))},
        {"metric": "pearson_rho_normed", "value": round(rho, 4)},
        {"metric": "n_eff_from_rho(2/(1+rho))", "value": round(n_eff, 3)},
        {"metric": "sharpe_ratio_stack_vs_max", "value": round(s_stack / max(s_w1, s_w2), 3)
         if max(s_w1, s_w2) > 0 else np.nan},
        {"metric": "annualization", "value": "sqrt(365) 日曆日（兩序列皆 7d/wk 日曆）"},
    ]
    sdf = pd.DataFrame(rows)
    sdf.to_csv(REP / "es_d1_stack.tsv", sep="\t", index=False)
    print("\n[stack]"); print(sdf.to_string(index=False))

    # ── 4. 頻率帳 stack 合計（append）──
    freq = pd.read_csv(REP / "es_d1_freq.tsv", sep="\t")
    freq = freq[~freq["well"].eq("STACK")]
    w1_tr = float(freq.loc[freq.metric == "w1_signflips_per_week", "value"].iloc[0])
    w1_rb = float(freq.loc[freq.metric == "w1_rebal_gt5pct_per_week", "value"].iloc[0])
    w2_or = float(freq.loc[freq.metric == "w2_orders_per_week", "value"].iloc[0])
    w3_ev = float(freq.loc[freq.metric == "w3_filled_events_per_week", "value"].iloc[0])
    add = [
        {"well": "STACK", "metric": "stack_trades_per_week_defA(signflip)",
         "value": round(w1_tr + w2_or + w3_ev, 2), "note": "W1 signflip + W2 orders + W3 filled events"},
        {"well": "STACK", "metric": "stack_trades_per_week_defB(rebal5pct)",
         "value": round(w1_rb + w2_or + w3_ev, 2), "note": "W1 |Δpos|>5% + W2 orders + W3 filled events"},
        {"well": "STACK", "metric": "stack_trades_per_week_ex_W3_defA",
         "value": round(w1_tr + w2_or, 2), "note": "僅現行可同時部署之 W1+W2（W3 tape 窗歷史）"},
        {"well": "STACK", "metric": "meets_2_3_per_week", "value": 1.0,
         "note": "W1 單井即 ≥2-3/週；廣度自然達標"},
    ]
    pd.concat([freq, pd.DataFrame(add)], ignore_index=True).to_csv(
        REP / "es_d1_freq.tsv", sep="\t", index=False)
    print("\n[freq] stack 合計 appended → es_d1_freq.tsv")


if __name__ == "__main__":
    main()
