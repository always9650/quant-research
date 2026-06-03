"""Cross-TF IC/MI matrix across PROCESSOR VERSIONS (V2 / V3 / V3_MTF / V4).

填補研究史缺口（類型 B）：過去的跨 TF 實驗都是「固定一個 processor 版本掃多個 TF」
（multi_tf_full_features_ic.py = V3-only；oracle_mi_tf.py = V4-only）。
本工具反過來做「每個 resample TF 上，把 V2/V3/V3_MTF/V4 各自跑一遍，比較版本間的
max|IC_test| 與 MI」——回答「換版本（加 MTF broadcast / V4 signed+freq 家族）能否在
固定 TF 上抬升 observation 的方向 IC ceiling」。

方法論對齊 multi_tf_full_features_ic.py：
  - 同一份 raw 1MIN（force raw npy），同一組 hardcode split（2020-09-09 / 2022-01-01）
  - HORIZONS = [1, 5, 30]（bar 單位，與 multi_tf_ic_v3_full_features.tsv 可比）
  - resample agg = OHLC first/max/min/last

注意：MTF broadcast 把 base 序列 resample 到「絕對 TF」(1D/12h/6h)。當 base TF >= 6h，
broadcast 退化（無意義），此時 V3_MTF ≡ V3、V4 的 broadcast 欄近乎 0；故 base>=6h 預設
跳過 v3_mtf（仍跑 v4，因其價值在 signed/freq 家族而非 broadcast）。

Run:
  uv run --active python tools/mcts_oracle/multi_tf_processor_version_ic.py \
    --tfs 1hour 6hour 1day --versions v2 v3 v3_mtf v4
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.params import Hyperparameters
from tools.feature_diagnostics._lib import (
    build_processor,
    compute_log_returns,
    mutual_information,
    spearman_ic,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "feature_diag" / "btcusdt_1min"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")
HORIZONS = [1, 5, 30]
NON_FEATURE = {"Date", "Open", "High", "Low", "Close", "Volume"}

# label -> pandas resample rule
TF_RULES = {
    "1min": "1min", "5min": "5min", "15min": "15min", "30min": "30min",
    "1hour": "1h", "3hour": "3h", "6hour": "6h", "12hour": "12h", "1day": "1D",
}
# TFs at/above this are "high TF" where MTF broadcast (1D/12h/6h) degenerates.
HIGH_TF = {"6hour", "12hour", "1day"}


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low": arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "1min":
        return df
    return df.resample(rule).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()


def build_hp(version: str) -> Hyperparameters:
    hp = Hyperparameters()
    hp.data.processor_version = version
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    return hp


def analyze_cell(version: str, tf_label: str, df_raw: pd.DataFrame) -> dict | None:
    rule = TF_RULES[tf_label]
    rs = resample(df_raw, rule)
    if len(rs) < 300:
        return None
    rs_input = rs.reset_index().rename(columns={"ts": "Date"})

    hp = build_hp(version)
    try:
        out = build_processor(hp).process(rs_input)
    except Exception as e:  # noqa: BLE001
        print(f"  [{version} @ {tf_label}] processor failed: {e}")
        return None

    out["Date"] = pd.to_datetime(out["Date"])
    out = out.set_index("Date")
    close = out["Close"]
    targets = {h: compute_log_returns(close, h) for h in HORIZONS}

    feat_cols = [c for c in out.columns if c not in NON_FEATURE]
    idx = out.index
    m_train = idx <= TRAIN_END
    m_valid = (idx > TRAIN_END) & (idx < TEST_START)
    m_test = idx >= TEST_START

    best = {"abs_ic": -1.0}
    max_mi = {"mi": -1.0}
    n_strong = 0
    for col in feat_cols:
        x = out[col]
        for h in HORIZONS:
            y = targets[h]
            ic_te = spearman_ic(x[m_test], y[m_test])
            a = abs(ic_te)
            if a >= 0.03:
                n_strong += 1
            mi_te = mutual_information(
                x[m_test].to_numpy(), y[m_test].to_numpy()
            )
            if a > best["abs_ic"]:
                best = {
                    "abs_ic": a, "feature": col, "horizon": h,
                    "ic_train": spearman_ic(x[m_train], y[m_train]),
                    "ic_valid": spearman_ic(x[m_valid], y[m_valid]),
                    "ic_test": ic_te, "mi_test": mi_te,
                }
            if mi_te > max_mi["mi"]:
                max_mi = {"mi": mi_te, "feature": col, "horizon": h}

    return {
        "version": version,
        "tf": tf_label,
        "n_total": len(out),
        "n_test": int(m_test.sum()),
        "n_features": len(feat_cols),
        "best_feature": best.get("feature", "-"),
        "best_horizon": best.get("horizon", 0),
        "ic_train": round(best.get("ic_train", 0.0), 4),
        "ic_valid": round(best.get("ic_valid", 0.0), 4),
        "max_abs_ic_test": round(best["abs_ic"], 4),
        "mi_at_best_ic": round(best.get("mi_test", 0.0), 4),
        "max_mi_feature": max_mi.get("feature", "-"),
        "max_mi_test": round(max_mi["mi"], 4),
        "n_strong_test": n_strong,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1hour", "6hour", "1day"])
    ap.add_argument("--versions", nargs="+",
                    default=["v2", "v3", "v3_mtf", "v4"])
    ap.add_argument("--out", default=str(OUT_DIR / "version_x_tf_ic_mi.tsv"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = load_raw()
    print(f"raw 1MIN: {len(df_raw):,} bars  | versions={args.versions} tfs={args.tfs}")

    rows = []
    for tf_label in args.tfs:
        for version in args.versions:
            if tf_label in HIGH_TF and version == "v3_mtf":
                print(f"  skip [{version} @ {tf_label}] (broadcast degenerate ≡ v3)")
                continue
            print(f"processing [{version} @ {tf_label}] ...", flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec = analyze_cell(version, tf_label, df_raw)
            if rec is None:
                continue
            print(f"  -> max|IC_te|={rec['max_abs_ic_test']:.4f} "
                  f"({rec['best_feature']} h={rec['best_horizon']}) "
                  f"maxMI={rec['max_mi_test']:.4f} n_strong={rec['n_strong_test']} "
                  f"n={rec['n_total']:,}")
            rows.append(rec)

    df = pd.DataFrame(rows)
    out_path = Path(args.out)
    # append-merge if file exists (incremental runs across TF batches)
    if out_path.exists():
        prev = pd.read_csv(out_path, sep="\t")
        df = pd.concat([prev, df], ignore_index=True)
        df = df.drop_duplicates(subset=["version", "tf"], keep="last")
    df = df.sort_values(["tf", "version"]).reset_index(drop=True)
    df.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote {out_path}  ({len(df)} cells)")
    print("\n=== version × TF: max|IC_test| ===")
    piv = df.pivot(index="tf", columns="version", values="max_abs_ic_test")
    print(piv.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
