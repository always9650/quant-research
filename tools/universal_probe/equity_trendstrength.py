"""cross_asset_equity 補充探針 1 — 動量「變化幅度」對 pos 準確度的關係。

問題（用戶 Q3）：pos=sign(Close[t]−Close[t−L]) 只用符號；若按「動量強度」分桶，
強動量是否方向命中率更高、net edge 更大？→ 決定「加幅度過濾器」是否有料。

方法（全離線，慢速載體 L=250/H=20，pooled 美股20 + crypto9 分開報）：
  - 每個 rebalance bar：strength = |log(C/C[t−L])| / (σ·√L)（vol-scaled 動量幅度，= |vsr_L|）。
  - pos = sign(動量)，fwd = log(C[t+H]/C[t])。hit = (pos·sign(fwd) > 0)。
  - 按 strength 五分位分桶 → 各桶 hit-rate、mean(pos·fwd)（方向報酬）、net@10bps。
  - 若高 strength 桶 hit-rate / edge 顯著 > 低桶 → 幅度過濾器有料；持平 → 符號已足夠。

執行：uv run python tools/universal_probe/equity_trendstrength.py
輸出：autoresearch/cross_asset_equity/cae_005_trendstrength.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402
from tools.universal_probe.equity_g3 import EQUITY_POS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_equity"
L, H = 250, 20
N_BINS = 5


def signals(syms) -> pd.DataFrame:
    rows = []
    for s in syms:
        c = load_close(s, "1day").to_numpy()
        if len(c) <= L + H:
            continue
        lc = np.log(c)
        r1 = np.diff(lc, prepend=lc[0])
        sigma = pd.Series(r1).ewm(span=60, min_periods=20).std().to_numpy()
        reb = np.arange(L, len(c) - H, H)
        mom = lc[reb] - lc[reb - L]
        strength = np.abs(mom) / (sigma[reb] * np.sqrt(L) + 1e-12)
        pos = np.sign(mom)
        fwd = lc[reb + H] - lc[reb]
        ok = np.isfinite(strength) & (sigma[reb] > 0)
        for st, p, f in zip(strength[ok], pos[ok], fwd[ok]):
            rows.append((s, st, p, f))
    return pd.DataFrame(rows, columns=["sym", "strength", "pos", "fwd"])


def report(name, df):
    df = df.copy()
    df["dir_ret"] = df["pos"] * df["fwd"]
    df["hit"] = (df["dir_ret"] > 0).astype(int)
    df["bin"] = pd.qcut(df["strength"], N_BINS, labels=False, duplicates="drop")
    g = df.groupby("bin").agg(
        n=("hit", "size"), strength_med=("strength", "median"),
        hit_rate=("hit", "mean"), mean_dir_ret_bps=("dir_ret", lambda x: x.mean() * 1e4))
    print(f"\n=== {name}（L={L} H={H}, strength 五分位）===")
    print(g.round({"strength_med": 3, "hit_rate": 4, "mean_dir_ret_bps": 1}).to_string())
    lo, hi = g.iloc[0], g.iloc[-1]
    print(f"  最高 vs 最低桶：hit {hi.hit_rate:.3f} vs {lo.hit_rate:.3f} (Δ{hi.hit_rate-lo.hit_rate:+.3f}) | "
          f"dir_ret {hi.mean_dir_ret_bps:+.0f} vs {lo.mean_dir_ret_bps:+.0f} bps")
    g.insert(0, "universe", name)
    return g.reset_index()


def main():
    eq = report("equity20", signals(EQUITY_POS))
    cr = report("crypto9", signals(UNIVERSE9))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([eq, cr]).to_csv(OUT / "cae_005_trendstrength.tsv", sep="\t", index=False)
    print("\n判讀：若高 strength 桶 hit-rate/dir_ret 單調且顯著 > 低桶 → 幅度過濾器有料；持平/非單調 → 符號已足。")


if __name__ == "__main__":
    main()
