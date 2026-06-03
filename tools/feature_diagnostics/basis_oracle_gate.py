"""Layer-1 gate for the BASIS (perp premium index) modality — L-MO16 Tier 1.

新資料模態 = 帶進 OHLCV 推導不出的資訊。basis(perp premium index) 是此環境下
唯一可免費取得且覆蓋研究期的新模態（L2/OI 受 30天/沙箱限制不可得）。

本探針回答 go/no-go gate：
  (1) oracle-MI：MI(basis_feature, oracle 最優動作 argmax(V_short,V_flat,V_long))
      對標 L-MO16 門檻 ~0.1；OHLCV 1MIN baseline 0.0135（features-MI），過 ~0.05 才有意義。
  (2) forward-return IC/MI：對標 OHLCV 1MIN ceiling 0.0577 / MI 0.0172。

basis 特徵（皆 causal，bar t 收盤已知）：
  basis            premium_close
  basis_z          rolling z-score（zwin=240）→ 極端值 = 擁擠/反轉
  basis_chg        premium_close.diff()
  basis_absz       |basis_z|（無號極端度）
  basis_hl         premium_high - premium_low（bar 內 basis 波動）

Run（須先有 Datas/external/BTCUSDT_premium_index.parquet）:
  uv run --active python tools/feature_diagnostics/basis_oracle_gate.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_log_returns,
    mutual_information,
    spearman_ic,
)

REPO = Path(__file__).resolve().parents[2]
ORACLE_DIR = REPO / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
BASIS_PARQUET = REPO / "Datas" / "external" / "BTCUSDT_premium_index.parquet"
OUT = REPO / "autoresearch" / "feature_diag" / "btcusdt_1min" / "basis_oracle_gate.tsv"

D = "D120"
HORIZONS = [1, 5, 30, 60, 240]
ZWIN = 240
# 參考線
OHLCV_IC_CEILING = 0.0577
OHLCV_ORACLE_MI = 0.0135
GATE_MI = 0.05  # 過此才值得進 RL（保守，L-MO16 嚴格 gate 0.1）


def build_basis_features(df: pd.DataFrame) -> pd.DataFrame:
    s = df["premium_close"]
    out = pd.DataFrame(index=df.index)
    out["basis"] = s
    mean = s.rolling(ZWIN).mean()
    std = s.rolling(ZWIN).std()
    out["basis_z"] = (s - mean) / (std + 1e-12)
    out["basis_chg"] = s.diff()
    out["basis_absz"] = out["basis_z"].abs()
    out["basis_hl"] = df["premium_high"] - df["premium_low"]
    return out


def oracle_action(o: pd.DataFrame) -> pd.Series:
    """最優方向 = argmax(V_short, V_flat, V_long)：0=short,1=flat,2=long。"""
    V = o[["V_short", "V_flat", "V_long"]].to_numpy()
    return pd.Series(np.argmax(V, axis=1), index=o.index)


def main() -> int:
    if not BASIS_PARQUET.exists():
        raise SystemExit(f"missing {BASIS_PARQUET} — 先跑 binance_collector.fetch_premium_index")
    basis = pd.read_parquet(BASIS_PARQUET)
    basis["ts"] = pd.to_datetime(basis["ts"]).dt.tz_localize(None)
    basis = basis.set_index("ts").sort_index()
    print(f"basis rows={len(basis):,} range {basis.index[0]} .. {basis.index[-1]}")

    rows = []
    for split in ("train", "valid", "test"):
        op = ORACLE_DIR / f"BTCUSDT_1min_{D}_{split}.parquet"
        if not op.exists():
            print(f"  skip {split}: no oracle parquet")
            continue
        o = pd.read_parquet(op)
        o["ts"] = pd.to_datetime(o["ts"]).dt.tz_localize(None)
        o = o.set_index("ts").sort_index()

        # 對齊 basis 到 oracle 分鐘
        feats = build_basis_features(basis)
        merged = o[["close", "V_short", "V_flat", "V_long"]].join(feats, how="inner")
        if len(merged) < 1000:
            print(f"  {split}: only {len(merged)} aligned rows — skip")
            continue
        a_star = oracle_action(merged)
        close = merged["close"]
        targets = {h: compute_log_returns(close, h) for h in HORIZONS}
        feat_cols = ["basis", "basis_z", "basis_chg", "basis_absz", "basis_hl"]
        print(f"\n[{split}] aligned={len(merged):,}  oracle action dist={a_star.value_counts(normalize=True).round(3).to_dict()}")
        for c in feat_cols:
            x = merged[c]
            omi = mutual_information(x.to_numpy(), a_star.to_numpy())
            # best forward-return IC across horizons
            best_ic, best_h, best_fmi = 0.0, 0, 0.0
            for h in HORIZONS:
                ic = spearman_ic(x, targets[h])
                if abs(ic) > abs(best_ic):
                    best_ic, best_h = ic, h
                    best_fmi = mutual_information(x.to_numpy(), targets[h].to_numpy())
            rows.append({
                "split": split, "feature": c,
                "oracle_MI": round(omi, 4),
                "best_fwd_IC": round(best_ic, 4), "ic_h": best_h,
                "fwd_MI": round(best_fmi, 4),
            })
            print(f"   {c:11s} oracle_MI={omi:.4f}  best_fwd_IC={best_ic:+.4f}@h{best_h}  fwd_MI={best_fmi:.4f}")

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, sep="\t", index=False)
    print(f"\nwrote {OUT}")

    # Gate verdict（看 valid+test 的最大 oracle-MI）
    vt = res[res["split"].isin(["valid", "test"])]
    if not vt.empty:
        mx = vt.loc[vt["oracle_MI"].abs().idxmax()]
        mxic = vt.loc[vt["best_fwd_IC"].abs().idxmax()]
        print("\n=== GATE 判定（valid+test）===")
        print(f"  max oracle-MI = {mx['oracle_MI']:.4f} ({mx['feature']}/{mx['split']})  "
              f"vs OHLCV baseline {OHLCV_ORACLE_MI} / gate {GATE_MI}")
        print(f"  max |fwd IC|  = {abs(mxic['best_fwd_IC']):.4f} ({mxic['feature']}/{mxic['split']})  "
              f"vs OHLCV ceiling {OHLCV_IC_CEILING}")
        passed = abs(mx["oracle_MI"]) >= GATE_MI or abs(mxic["best_fwd_IC"]) > OHLCV_IC_CEILING * 1.5
        print(f"  → {'PASS：值得進 RL' if passed else 'NoGo：basis 未過 gate（與 funding 冗餘 L-MO10 一致？）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
