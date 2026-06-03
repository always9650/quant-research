"""Layer-1 gate for the TAKER ORDER-FLOW modality — L-MO16 Tier 1.

taker buy/sell imbalance（klines 第9欄）是此環境唯一可免費全歷史取得的
order-flow / 「L2 imbalance」替代模態（真 L2 depth 無歷史、OI 30天）。

特徵（皆 causal）：
  ti              taker_imbalance = (2·taker_buy − vol)/vol（per-bar 主動失衡）
  ti_{5,30,240}   rolling mean → 持續買/賣壓
  ti_z            rolling z-score(240)
  netflow_{30,240} 量加權淨主動流 = Σ(2·tbb−vol)/Σvol（OFI-like）
  vol_z           rolling z-score 量（活躍度）

gate 同 basis：oracle-MI(feature, argmax V*) vs 0.05 / OHLCV baseline 0.0135；
forward-IC vs OHLCV ceiling 0.0577。

Run（須先有 Datas/external/BTCUSDT_spot_taker.parquet）:
  uv run --active python tools/feature_diagnostics/taker_flow_oracle_gate.py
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
TAKER_PARQUET = REPO / "Datas" / "external" / "BTCUSDT_spot_taker.parquet"
OUT = REPO / "autoresearch" / "feature_diag" / "btcusdt_1min" / "taker_flow_oracle_gate.tsv"

D = "D120"
HORIZONS = [1, 5, 30, 60, 240]
OHLCV_IC_CEILING = 0.0577
OHLCV_ORACLE_MI = 0.0135
GATE_MI = 0.05


def build_taker_features(df: pd.DataFrame) -> pd.DataFrame:
    ti = df["taker_imbalance"]
    vol = df["volume"]
    signed = 2 * df["taker_buy_base"] - vol
    out = pd.DataFrame(index=df.index)
    out["ti"] = ti
    for w in (5, 30, 240):
        out[f"ti_{w}"] = ti.rolling(w).mean()
    m = ti.rolling(240).mean(); s = ti.rolling(240).std()
    out["ti_z"] = (ti - m) / (s + 1e-12)
    for w in (30, 240):
        out[f"netflow_{w}"] = signed.rolling(w).sum() / (vol.rolling(w).sum() + 1e-9)
    vm = vol.rolling(240).mean(); vs = vol.rolling(240).std()
    out["vol_z"] = ((vol - vm) / (vs + 1e-9)).clip(-5, 5)
    return out


def oracle_action(o: pd.DataFrame) -> pd.Series:
    V = o[["V_short", "V_flat", "V_long"]].to_numpy()
    return pd.Series(np.argmax(V, axis=1), index=o.index)


def main() -> int:
    if not TAKER_PARQUET.exists():
        raise SystemExit(f"missing {TAKER_PARQUET}")
    tk = pd.read_parquet(TAKER_PARQUET)
    tk["ts"] = pd.to_datetime(tk["ts"]).dt.tz_localize(None)
    tk = tk.set_index("ts").sort_index()
    print(f"taker rows={len(tk):,} range {tk.index[0]} .. {tk.index[-1]}")

    rows = []
    for split in ("train", "valid", "test"):
        op = ORACLE_DIR / f"BTCUSDT_1min_{D}_{split}.parquet"
        if not op.exists():
            continue
        o = pd.read_parquet(op)
        o["ts"] = pd.to_datetime(o["ts"]).dt.tz_localize(None)
        o = o.set_index("ts").sort_index()
        feats = build_taker_features(tk)
        merged = o[["close", "V_short", "V_flat", "V_long"]].join(feats, how="inner").dropna()
        if len(merged) < 1000:
            print(f"  {split}: only {len(merged)} aligned — skip")
            continue
        a_star = oracle_action(merged)
        targets = {h: compute_log_returns(merged["close"], h) for h in HORIZONS}
        feat_cols = [c for c in feats.columns]
        print(f"\n[{split}] aligned={len(merged):,}")
        for c in feat_cols:
            x = merged[c]
            omi = mutual_information(x.to_numpy(), a_star.to_numpy())
            best_ic, best_h, best_fmi = 0.0, 0, 0.0
            for h in HORIZONS:
                ic = spearman_ic(x, targets[h])
                if abs(ic) > abs(best_ic):
                    best_ic, best_h = ic, h
                    best_fmi = mutual_information(x.to_numpy(), targets[h].to_numpy())
            rows.append({"split": split, "feature": c, "oracle_MI": round(omi, 4),
                         "best_fwd_IC": round(best_ic, 4), "ic_h": best_h, "fwd_MI": round(best_fmi, 4)})
            print(f"   {c:11s} oracle_MI={omi:.4f}  best_fwd_IC={best_ic:+.4f}@h{best_h}  fwd_MI={best_fmi:.4f}")

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, sep="\t", index=False)
    print(f"\nwrote {OUT}")
    vt = res[res["split"].isin(["valid", "test"])]
    if not vt.empty:
        mx = vt.loc[vt["oracle_MI"].abs().idxmax()]
        mxic = vt.loc[vt["best_fwd_IC"].abs().idxmax()]
        print("\n=== GATE 判定（valid+test）===")
        print(f"  max oracle-MI = {mx['oracle_MI']:.4f} ({mx['feature']}/{mx['split']})  vs baseline {OHLCV_ORACLE_MI} / gate {GATE_MI}")
        print(f"  max |fwd IC|  = {abs(mxic['best_fwd_IC']):.4f} ({mxic['feature']}/{mxic['split']})  vs ceiling {OHLCV_IC_CEILING}")
        passed = abs(mx["oracle_MI"]) >= GATE_MI or abs(mxic["best_fwd_IC"]) > OHLCV_IC_CEILING * 1.5
        print(f"  → {'PASS：值得進 RL' if passed else 'NoGo：order-flow 未過 gate'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
