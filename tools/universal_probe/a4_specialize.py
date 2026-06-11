"""crypto_universal Phase A4 (Q4) — 特化：per-symbol calibration 疊在通用規則上有無增量。

LLM 類比後半：通用基座（rule TSMOM）已立（G1–G3），特化（per-symbol 校準）是否
帶來超出 noise 的增量？design.md §2：僅報告，不設殺點。

四臂（同 eval 窗、G1/G2/G3 同口徑 net@maker per-bar 報酬）：
  pure       ：sign(r_42bars) ±1（純通用）
  global_tau ：|vsr| < τ → 空手；τ 在 calib 窗 pooled 校準（通用＋通用閾值）
  sym_tau    ：τ_s per-symbol 在 calib 窗各自校準（特化閾值）
  sym_vol    ：pos = sign × clip(σ*_s/σ_t, 0.25, 1.5)，σ*_s = calib 窗中位波動（特化 sizing）

dev（< 2024-12-11）內時間切 calib 70% / eval 30%——特化參數只在 calib 選，eval 比增量。
增量 vs noise：Δ(arm − pure) 的跨標的中位數與正負標的數。

執行：uv run python tools/universal_probe/a4_specialize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

DEV_END = pd.Timestamp("2024-12-11")
L_BARS, H_BARS = 42, 6
MAKER = 2.0 / 1e4
BARS_PER_YEAR = 2190
CALIB_FRAC = 0.70
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def prep(close: pd.Series):
    c = close[close.index < DEV_END]
    arr = c.to_numpy()
    r1 = pd.Series(np.log(arr)).diff()
    sigma = r1.ewm(span=180, min_periods=60).std().to_numpy()
    reb = np.arange(L_BARS, len(arr), H_BARS)
    mom = arr[reb] - arr[reb - L_BARS]
    vsr = (np.log(arr[reb] / arr[reb - L_BARS]) / (sigma[reb] * np.sqrt(L_BARS)))
    ret = np.empty(len(arr))
    ret[0] = 0.0
    ret[1:] = arr[1:] / arr[:-1] - 1.0
    return c.index, ret, sigma, reb, np.sign(mom), vsr


def run_arm(index, ret, reb, target_pos) -> pd.Series:
    """target_pos: per-rebalance 目標倉位（含 0 / 分數）。回傳 per-bar 淨報酬序列。"""
    n = len(ret)
    pos = np.full(n, np.nan)
    for i, t in enumerate(reb):
        pos[t:min(t + H_BARS, n)] = target_pos[i]
    pos_prev = np.concatenate([[np.nan], pos[:-1]])
    turnover = np.zeros(n)
    prev = np.concatenate([[0.0], target_pos[:-1]])
    turnover[reb] = np.abs(target_pos - prev)
    net = pos_prev * ret - turnover * MAKER
    return pd.Series(net, index=index).dropna()


def ann_stats(x: pd.Series) -> tuple[float, float]:
    sd = x.std()
    return float(x.mean() * BARS_PER_YEAR * 100), \
        float(x.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else np.nan


def main() -> None:
    rows = []
    for s in UNIVERSE9:
        index, ret, sigma, reb, sig, vsr = prep(load_close(s, "4hour"))
        cut_bar = int(len(ret) * CALIB_FRAC)
        is_eval = index >= index[cut_bar]
        reb_calib = reb < cut_bar

        def eval_net(target_pos):
            sr = run_arm(index, ret, reb, target_pos)
            return sr[is_eval.reindex(sr.index, fill_value=False) if hasattr(is_eval, 'reindex') else sr.index >= index[cut_bar]]

        # calib 期選 τ：以 calib 窗總淨報酬最大化
        def calib_score(tau):
            tp = np.where(np.abs(vsr) >= tau, sig, 0.0)
            sr = run_arm(index, ret, reb, tp)
            return float(sr[sr.index < index[cut_bar]].sum())

        taus = {tau: calib_score(tau) for tau in TAU_GRID}
        tau_s = max(taus, key=taus.get)

        sigma_star = float(np.nanmedian(sigma[:cut_bar]))
        size = np.clip(sigma_star / np.where(sigma[reb] > 0, sigma[reb], np.nan), 0.25, 1.5)

        arms = {
            "pure": sig,
            "sym_tau": np.where(np.abs(vsr) >= tau_s, sig, 0.0),
            "sym_vol": sig * np.nan_to_num(size, nan=1.0),
        }
        rec = {"symbol": s, "tau_s": tau_s}
        for name, tp in arms.items():
            sr = run_arm(index, ret, reb, tp)
            sr_eval = sr[sr.index >= index[cut_bar]]
            ann, sh = ann_stats(sr_eval)
            rec[f"{name}_ann"] = round(ann, 2)
            rec[f"{name}_sharpe"] = round(sh, 3)
        rows.append(rec)
        # 留 calib 分數供 global τ
        rec["_tau_scores"] = taus

    # global τ：pooled calib 分數最大
    g_scores = {tau: sum(r["_tau_scores"][tau] for r in rows) for tau in TAU_GRID}
    g_tau = max(g_scores, key=g_scores.get)
    for r, s in zip(rows, UNIVERSE9):
        index, ret, sigma, reb, sig, vsr = prep(load_close(s, "4hour"))
        cut_bar = int(len(ret) * CALIB_FRAC)
        tp = np.where(np.abs(vsr) >= g_tau, sig, 0.0)
        sr = run_arm(index, ret, reb, tp)
        sr_eval = sr[sr.index >= index[cut_bar]]
        ann, sh = ann_stats(sr_eval)
        r["global_tau_ann"], r["global_tau_sharpe"] = round(ann, 2), round(sh, 3)
        del r["_tau_scores"]

    df = pd.DataFrame(rows)
    print(f"global τ = {g_tau}")
    print(df.to_string(index=False))
    print("\n=== Δ vs pure（eval 窗 ann return pp）===")
    for arm in ("global_tau", "sym_tau", "sym_vol"):
        d = df[f"{arm}_ann"] - df["pure_ann"]
        print(f"{arm:>10s}: median={d.median():+.2f}pp | 正增量標的 {(d > 0).sum()}/9 | "
              f"IQR=[{d.quantile(.25):+.2f},{d.quantile(.75):+.2f}]")
    out = Path(__file__).resolve().parents[2] / "autoresearch/crypto_universal/reports/uni_006_a4_specialize.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
