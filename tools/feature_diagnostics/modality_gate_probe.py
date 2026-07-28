"""modality_gate — 新資料模態離線 oracle-MI gate 探針(campaign btcusdt_1min_modality_gate)。

設計凍結:autoresearch/btcusdt_1min_modality_gate/design.md(FROZEN 2026-07-28)。
零 RL、HGB fits=0。主判準 = ΔMI_excess(shuffle-null 校正的 joint KSG 邊際 MI),
三級門檻 報讀 0.05 / 立案 0.1 / 重建 0.3。

載體(逐字沿用):
  - oracle 目標:mcts_oracle oracle_signals D60 {train,valid} parquet 之 best_target_flat
    (test parquet 本 campaign 不讀)
  - 單獨 MI:sklearn mutual_info_classif(subsample 50k、rng(0)、random_state=0)
    — 同 tools/mcts_oracle/joint_v3_mtf_funding.py
  - joint MI:KSG/Ross-2014 多變量推廣(k=3、rank-gauss + 1e-10 抖動、subsample 50k、seed 0)
  - 1MIN joint baseline:V3_TOP4 + MTF9 = 13 條(BTCUSDT_1min_v3_mtf.npy, bar_idx 對齊)
  - 高 TF:oracle_mi_tf.py 之 DP 機制(D=20)+ 該 TF V4 單獨-MI top-13 baseline

子命令:
  fetch-m1   下載 Binance Vision futures metrics 日檔(DNS 污染以 --resolve IP 繞過)
             → Datas/external/BTCUSDT_metrics_5m.parquet
  fetch-m3   yfinance DXY 日線 → Datas/external/macro/DXY_1d.parquet
  build-m2   Datas/l2/aggTrades 日檔 → Datas/external/modality_gate_m2_1min.parquet
  smoke      S0 三錨(1MIN RSI_100 / 1D best_mi / KSG 自檢)
  gate       --modality m1|m2|m3 → results_gate.tsv + reports/ per-feature 明細

Run:
  uv run --active python tools/feature_diagnostics/modality_gate_probe.py smoke
  uv run --active python tools/feature_diagnostics/modality_gate_probe.py gate --modality m2
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import norm, rankdata
from sklearn.feature_selection import mutual_info_classif

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

def _resolve_repo() -> Path:
    """worktree 內開發時 gitignored 資料檔(Datas/、oracle parquet)只在主 repo,
    以 git common dir 回落到主 repo 根。"""
    here = Path(__file__).resolve().parents[2]
    if (here / "Datas" / "BTCUSDT_1min_raw.npy").exists():
        return here
    r = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=here,
                       capture_output=True, text=True, check=True)
    return Path(r.stdout.strip()).resolve().parent


REPO = _resolve_repo()
ORACLE_DIR = REPO / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
MO_REPORTS = REPO / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
CAMP = REPO / "autoresearch" / "btcusdt_1min_modality_gate"
OUT_TSV = CAMP / "results_gate.tsv"
REPORTS = CAMP / "reports"

V3MTF_NPY = REPO / "Datas" / "BTCUSDT_1min_v3_mtf.npy"
V3MTF_TXT = REPO / "Datas" / "BTCUSDT_1min_v3_mtf.txt"
RAW_NPY = REPO / "Datas" / "BTCUSDT_1min_raw.npy"
AGG_DIR = REPO / "Datas" / "l2" / "aggTrades"
M1_PARQ = REPO / "Datas" / "external" / "BTCUSDT_metrics_5m.parquet"
M2_PARQ = REPO / "Datas" / "external" / "modality_gate_m2_1min.parquet"
M3_PARQ = REPO / "Datas" / "external" / "macro" / "DXY_1d.parquet"

V3_TOP = ["RSI_HLC3_100", "RSI_100", "Regime_Quadrant_100", "BB_Position_100"]

# design §0 凍結三級門檻(套 ΔMI_excess)
TH_REPORT, TH_CASE, TH_RECON = 0.05, 0.10, 0.30
N_VALID_FLOOR = 1000
KSG_K = 3
N_SUB = 50_000
N_NULL = 5

M1_START, M1_END = "2020-09-01", "2021-12-31"
M1_IP_DEFAULT = "65.9.180.6"
M1_URL = ("https://data.binance.vision/data/futures/um/daily/metrics/"
          "BTCUSDT/BTCUSDT-metrics-{d}.zip")


# ---------------------------------------------------------------- estimators

def single_mi(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, int]:
    """mutual_info_classif 逐字沿用 joint_v3_mtf_funding.py。回 (mi, n_finite)。"""
    mask = np.isfinite(x)
    n = int(mask.sum())
    if n < N_VALID_FLOOR:
        return float("nan"), n
    xu = x[mask].reshape(-1, 1)
    yu = y[mask]
    n_sub = min(N_SUB, len(xu))
    sel = rng.choice(len(xu), n_sub, replace=False)
    mi = float(mutual_info_classif(xu[sel], yu[sel], random_state=0)[0])
    return mi, n


def ksg_mi_cd(X: np.ndarray, y: np.ndarray, k: int = KSG_K, seed: int = 0) -> float:
    """KSG/Ross-2014 多變量 MI(連續 X ∈ R^d vs 離散 y),nats。

    sklearn _compute_mi_cd 的直接多維化:per-label kNN 半徑 → 全體 ball count。
    前處理:每維 rank-gauss + 1e-10 抖動(design §1 凍結)。
    """
    N, d = X.shape
    rng = np.random.default_rng(seed)
    Z = np.empty((N, d), dtype=np.float64)
    for j in range(d):
        r = rankdata(X[:, j], method="average") / (N + 1)
        Z[:, j] = norm.ppf(r)
    Z += 1e-10 * rng.standard_normal(Z.shape)

    radius = np.empty(N)
    k_all = np.empty(N, dtype=np.int64)
    label_n = np.empty(N, dtype=np.int64)
    for c in np.unique(y):
        mask = y == c
        nc = int(mask.sum())
        if nc <= 1:
            radius[mask] = np.nan
            continue
        kc = min(k, nc - 1)
        tree_c = cKDTree(Z[mask])
        dist, _ = tree_c.query(Z[mask], k=kc + 1, p=np.inf, workers=-1)
        radius[mask] = np.nextafter(dist[:, -1], 0)
        k_all[mask] = kc
        label_n[mask] = nc
    ok = np.isfinite(radius)
    tree = cKDTree(Z)
    m_all = tree.query_ball_point(Z[ok], radius[ok], p=np.inf,
                                  workers=-1, return_length=True)
    mi = (digamma(ok.sum()) + np.mean(digamma(k_all[ok]))
          - np.mean(digamma(label_n[ok])) - np.mean(digamma(m_all)))
    return float(max(0.0, mi))


def joint_delta(base: np.ndarray, mod: np.ndarray, y: np.ndarray,
                seed: int = 0) -> dict:
    """ΔMI = KSG(base∪mod) − KSG(base);null = mod 整組 circular shift × N_NULL。

    行對齊後 subsample N_SUB(seed 0)。回讀數 dict。
    """
    ok = np.isfinite(base).all(axis=1) & np.isfinite(mod).all(axis=1)
    n_valid = int(ok.sum())
    if n_valid < N_VALID_FLOOR:
        return {"n_valid": n_valid, "mi_base": np.nan, "mi_aug": np.nan,
                "dmi": np.nan, "null_mean": np.nan, "null_max": np.nan,
                "dmi_excess": np.nan}
    # circular shift 於完整(未 subsample)對齊序列上做,保留自相關
    idx_ok = np.where(ok)[0]
    rng = np.random.default_rng(seed)
    n_sub = min(N_SUB, n_valid)
    sel = rng.choice(n_valid, n_sub, replace=False)
    rows = idx_ok[sel]

    mi_base = ksg_mi_cd(base[rows], y[rows], seed=seed)
    mi_aug = ksg_mi_cd(np.hstack([base[rows], mod[rows]]), y[rows], seed=seed)
    dmi = mi_aug - mi_base

    nulls = []
    lo, hi = n_valid // 10, 9 * n_valid // 10
    for i in range(N_NULL):
        off = int(rng.integers(lo, hi))
        mod_shift = mod[idx_ok][np.roll(np.arange(n_valid), off)]
        mi_null = ksg_mi_cd(np.hstack([base[rows], mod_shift[sel]]), y[rows],
                            seed=seed)
        nulls.append(mi_null - mi_base)
    null_mean = float(np.mean(nulls))
    return {"n_valid": n_valid, "mi_base": mi_base, "mi_aug": mi_aug,
            "dmi": dmi, "null_mean": null_mean, "null_max": float(np.max(nulls)),
            "dmi_excess": dmi - null_mean}


# ---------------------------------------------------------------- data loading

def load_oracle_1min(split: str = "valid") -> pd.DataFrame:
    assert split in ("train", "valid"), "test 段本 campaign 零消費(design §2)"
    o = pd.read_parquet(ORACLE_DIR / f"BTCUSDT_1min_D60_{split}.parquet")
    o = o[o["best_target_flat"] >= 0].copy()
    o["ts"] = pd.to_datetime(o["ts"])
    if getattr(o["ts"].dt, "tz", None) is not None:
        o["ts"] = o["ts"].dt.tz_localize(None)
    return o.reset_index(drop=True)


def load_baseline13(bar_idx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    cols = V3MTF_TXT.read_text().strip().splitlines()
    arr = np.load(V3MTF_NPY, allow_pickle=True)
    names = [c for c in V3_TOP if c in cols] + [c for c in cols if c.startswith("MTF_")]
    cis = [cols.index(c) for c in names]
    return arr[np.ix_(bar_idx, cis)].astype(np.float64), names


def _omt():
    """import oracle_mi_tf 並補丁其資料路徑到主 repo(worktree 開發時)。"""
    import tools.mcts_oracle.oracle_mi_tf as omt
    omt.RAW_NPY = RAW_NPY
    return omt


def load_raw_1min() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "Close": arr[:, 4].astype(np.float64),
    }, index=pd.DatetimeIndex(pd.to_datetime(arr[:, 0])))


# ---------------------------------------------------------------- fetch / build

def cmd_fetch_m1(ip: str) -> int:
    days = pd.date_range(M1_START, M1_END, freq="D").strftime("%Y-%m-%d")
    tmp = REPO / "Datas" / "external" / "_m1_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    frames, misses = [], []
    for d in days:
        fz = tmp / f"{d}.zip"
        if not fz.exists() or fz.stat().st_size == 0:
            r = subprocess.run(
                ["curl", "-s", "--max-time", "30", "--retry", "2",
                 "--resolve", f"data.binance.vision:443:{ip}",
                 "-o", str(fz), M1_URL.format(d=d)], check=False)
            if r.returncode != 0 or not fz.exists() or fz.stat().st_size < 100:
                misses.append(d)
                continue
        try:
            with zipfile.ZipFile(fz) as zf:
                df = pd.read_csv(zf.open(zf.namelist()[0]))
            frames.append(df)
        except Exception:
            misses.append(d)
    out = pd.concat(frames, ignore_index=True)
    out["create_time"] = pd.to_datetime(out["create_time"])
    out = out.sort_values("create_time").drop_duplicates("create_time")
    M1_PARQ.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(M1_PARQ)
    print(f"m1 fetched: {len(out):,} rows 5min "
          f"{out['create_time'].iloc[0]} .. {out['create_time'].iloc[-1]}; "
          f"missing days={len(misses)} {misses[:5]}")
    return 0


def cmd_fetch_m3() -> int:
    import yfinance as yf
    df = yf.download("DX-Y.NYB", start="2017-08-01", end="2022-01-01",
                     interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].rename(columns={"Close": "dxy_close"})
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    M3_PARQ.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(M3_PARQ)
    print(f"m3 fetched: {len(df):,} daily bars {df.index[0].date()} .. {df.index[-1].date()}")
    return 0


def _load_agg_day(f: Path) -> pd.DataFrame:
    """aggTrades zip 讀法逐字沿用 l2_exec_pilot._load_day 慣例。"""
    with zipfile.ZipFile(f) as zf:
        name = zf.namelist()[0]
        df = pd.read_csv(zf.open(name), header=None, usecols=[1, 2, 5, 6],
                         names=["px", "qty", "ts", "mkr"], low_memory=False)
    if df["px"].dtype == object:  # header-row vintage
        df = df[pd.to_numeric(df["px"], errors="coerce").notna()]
        df["px"] = df["px"].astype(np.float64)
        df["qty"] = df["qty"].astype(np.float64)
        df["ts"] = df["ts"].astype(np.int64)
    ts = df["ts"].to_numpy(np.int64)
    if ts[0] > 10 ** 14:  # microsecond vintage
        ts = ts // 1000
    mkr = df["mkr"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    return pd.DataFrame({"px": df["px"].to_numpy(np.float64),
                         "qty": df["qty"].to_numpy(np.float64),
                         "dt": pd.to_datetime(ts, unit="ms"),
                         "taker_buy": ~mkr})


def cmd_build_m2() -> int:
    """303 日檔 → per-min 特徵(design §4 M2:7 條,per-day 獨立、日內 ≤60m、
    大小單門檻 = 前一日檔 per-trade size p90/p50、每日前 60min 丟棄)。"""
    files = sorted(AGG_DIR.glob("BTCUSDT-aggTrades-*.zip"))
    print(f"m2 build: {len(files)} day files")
    prev_p90 = prev_p50 = None
    day_frames = []
    for i, f in enumerate(files):
        tr = _load_agg_day(f)
        p90, p50 = tr["qty"].quantile(0.90), tr["qty"].quantile(0.50)
        if prev_p90 is None:
            prev_p90, prev_p50 = p90, p50
            continue  # 首檔僅供門檻,skip(design §4)
        sign = np.where(tr["taker_buy"], 1.0, -1.0)
        signed = sign * tr["qty"].to_numpy()
        large = tr["qty"].to_numpy() >= prev_p90
        small = tr["qty"].to_numpy() <= prev_p50
        g = pd.DataFrame({
            "n": 1.0, "vol": tr["qty"].to_numpy(),
            "lg_signed": np.where(large, signed, 0.0),
            "lg_vol": np.where(large, tr["qty"], 0.0),
            "sm_signed": np.where(small, signed, 0.0),
            "sm_vol": np.where(small, tr["qty"], 0.0),
            "px": tr["px"].to_numpy(), "signed": signed,
        }, index=pd.DatetimeIndex(tr["dt"]))
        m = g.resample("1min").agg(
            n=("n", "sum"), vol=("vol", "sum"),
            lg_signed=("lg_signed", "sum"), lg_vol=("lg_vol", "sum"),
            sm_signed=("sm_signed", "sum"), sm_vol=("sm_vol", "sum"),
            px_last=("px", "last"), signed_sum=("signed", "sum"))
        m["mean_size"] = m["vol"] / m["n"].replace(0, np.nan)
        dlogp = np.log(m["px_last"]).diff()

        def rz(s, w=60):
            mu, sd = s.rolling(w).mean(), s.rolling(w).std()
            return (s - mu) / (sd + 1e-12)

        feats = pd.DataFrame(index=m.index)
        feats["tsize_mean_z"] = rz(m["mean_size"])
        feats["tcount_z"] = rz(m["n"])
        feats["large_cvd_60"] = (m["lg_signed"].rolling(60).sum()
                                 / (m["lg_vol"].rolling(60).sum() + 1e-9))
        feats["large_cvd_15"] = (m["lg_signed"].rolling(15).sum()
                                 / (m["lg_vol"].rolling(15).sum() + 1e-9))
        feats["small_cvd_60"] = (m["sm_signed"].rolling(60).sum()
                                 / (m["sm_vol"].rolling(60).sum() + 1e-9))
        feats["large_share_60"] = (m["lg_vol"].rolling(60).sum()
                                   / (m["vol"].rolling(60).sum() + 1e-9))
        cov = dlogp.rolling(60).cov(m["signed_sum"])
        var = m["signed_sum"].rolling(60).var()
        feats["kyle_lambda_60"] = cov / (var + 1e-12)
        feats = feats.iloc[60:]  # 每日前 60min warmup 丟棄
        day_frames.append(feats)
        prev_p90, prev_p50 = p90, p50
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)} done")
    out = pd.concat(day_frames).sort_index()
    M2_PARQ.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(M2_PARQ)
    print(f"m2 built: {out.shape} {out.index[0]} .. {out.index[-1]}")
    return 0


# ---------------------------------------------------------------- modality features

def m1_features() -> pd.DataFrame:
    """design §4 M1:8 條;5min 端計算,shift(1) 防洩漏後由 caller ffill 到 1MIN。"""
    df = pd.read_parquet(M1_PARQ).set_index("create_time").sort_index()
    oi = df["sum_open_interest"].astype(np.float64)
    f = pd.DataFrame(index=df.index)
    f["oi_z_240"] = (oi - oi.rolling(48).mean()) / (oi.rolling(48).std() + 1e-9)
    f["oi_chg_60"] = np.log(oi / oi.shift(12))
    f["oi_chg_1440"] = np.log(oi / oi.shift(288))
    f["oi_pct_rank_30d"] = oi.rolling(8640).rank(pct=True)
    f["toptrader_ls_ratio"] = df["count_toptrader_long_short_ratio"].astype(np.float64)
    tt = f["toptrader_ls_ratio"]
    f["toptrader_ls_z_240"] = (tt - tt.rolling(48).mean()) / (tt.rolling(48).std() + 1e-9)
    f["taker_ls_vol_ratio"] = df["sum_taker_long_short_vol_ratio"].astype(np.float64)
    return f.shift(1)  # 只用已完成 5min bar


def m1_features_with_ret(close_1min: pd.Series) -> pd.DataFrame:
    f = m1_features()
    ret60 = np.log(close_1min / close_1min.shift(60))
    f5 = f.copy()
    oi_chg = f5["oi_chg_60"]
    r_at5 = ret60.reindex(f5.index, method="ffill")
    f5["oi_x_ret_60"] = np.sign(r_at5) * oi_chg
    return f5


def m3_features(close_1min: pd.Series) -> pd.DataFrame:
    """design §4 M3:6 條,日線 shift(1) 後 caller ffill。"""
    dxy = pd.read_parquet(M3_PARQ)["dxy_close"].astype(np.float64)
    btc_d = close_1min.resample("1D").last()
    btc_ret = np.log(btc_d / btc_d.shift(1))
    ret = np.log(dxy / dxy.shift(1))
    f = pd.DataFrame(index=dxy.index)
    f["dxy_ret_1d"] = ret
    f["dxy_ret_5d"] = np.log(dxy / dxy.shift(5))
    f["dxy_ret_20d"] = np.log(dxy / dxy.shift(20))
    f["dxy_z_60d"] = (dxy - dxy.rolling(60).mean()) / (dxy.rolling(60).std() + 1e-9)
    f["dxy_vol_20d"] = ret.rolling(20).std()
    f["btc_dxy_corr_20d"] = ret.rolling(20).corr(btc_ret.reindex(dxy.index))
    return f.shift(1)  # 昨日資訊


def modality_1min(modality: str) -> pd.DataFrame:
    close = load_raw_1min()["Close"]
    if modality == "m2":
        return pd.read_parquet(M2_PARQ)
    if modality == "m1":
        f5 = m1_features_with_ret(close)
        return f5.reindex(close.index, method="ffill")
    if modality == "m3":
        fd = m3_features(close)
        return fd.reindex(close.index, method="ffill")
    raise ValueError(modality)


# ---------------------------------------------------------------- gate

def append_result(row: dict) -> None:
    CAMP.mkdir(parents=True, exist_ok=True)
    hdr = not OUT_TSV.exists()
    pd.DataFrame([row]).to_csv(OUT_TSV, sep="\t", index=False, mode="a",
                               header=hdr, float_format="%.5f")


def verdict_of(dmi_excess: float, n_valid: int) -> str:
    if not np.isfinite(dmi_excess):
        return "invalid"
    if dmi_excess >= TH_CASE:
        return "CASE" if n_valid >= N_VALID_FLOOR else "over_line_n_insufficient"
    if dmi_excess >= TH_REPORT:
        return "GREY"
    return "NoGo"


def gate_1min(modality: str, split: str = "valid") -> None:
    print(f"\n===== gate {modality} @ 1MIN ({split}) =====")
    o = load_oracle_1min(split)
    y = o["best_target_flat"].to_numpy().astype(int)
    bar_idx = o["bar_idx"].to_numpy()
    ts = pd.DatetimeIndex(o["ts"])
    base, base_names = load_baseline13(bar_idx)
    mod = modality_1min(modality)
    mod_names = list(mod.columns)
    M = mod.reindex(ts).to_numpy(np.float64)

    rng = np.random.default_rng(0)
    rows = []
    for j, name in enumerate(mod_names):
        mi, n = single_mi(M[:, j], y, rng)
        rows.append({"feature": name, "n": n, "mi": mi})
        print(f"  single {name:22s} mi={mi if mi == mi else float('nan'):.5f} n={n:,}")
    sing = pd.DataFrame(rows).sort_values("mi", ascending=False)
    REPORTS.mkdir(parents=True, exist_ok=True)
    sing.to_csv(REPORTS / f"{modality}_single_mi_1MIN_{split}.tsv", sep="\t",
                index=False, float_format="%.5f")

    jd = joint_delta(base, M, y, seed=0)
    v = verdict_of(jd["dmi_excess"], jd["n_valid"])
    best = sing.iloc[0]
    row = {"modality": modality, "tf": "1MIN", "split": split,
           "n_valid": jd["n_valid"],
           "best_single_feat": best["feature"], "best_single_mi": best["mi"],
           "mi_joint_base": jd["mi_base"], "mi_joint_aug": jd["mi_aug"],
           "dmi": jd["dmi"], "dmi_null_mean": jd["null_mean"],
           "dmi_null_max": jd["null_max"], "dmi_excess": jd["dmi_excess"],
           "verdict": v}
    append_result(row)
    print(f"  joint base={jd['mi_base']:.5f} aug={jd['mi_aug']:.5f} "
          f"dmi={jd['dmi']:+.5f} null={jd['null_mean']:+.5f}"
          f"(max {jd['null_max']:+.5f}) excess={jd['dmi_excess']:+.5f} "
          f"n={jd['n_valid']:,} → {v}")


def gate_htf(modality: str, tfs: list[str]) -> None:
    """M1 高 TF 掃描:oracle_mi_tf.py DP 機制(D=20,valid split)+ V4 top-13 baseline。"""
    omt = _omt()
    D_MI, build_features, load_resampled, oracle_best_target = (
        omt.D_MI, omt.build_features, omt.load_resampled, omt.oracle_best_target)
    close = load_raw_1min()["Close"]
    mod_1m = (m1_features_with_ret(close).reindex(close.index, method="ffill")
              if modality == "m1" else m3_features(close).reindex(close.index, method="ffill"))
    for tf in tfs:
        print(f"\n===== gate {modality} @ {tf} (valid) =====")
        df_tf = load_resampled(tf)
        feats = build_features(df_tf, tf)
        oracle = oracle_best_target(df_tf, D_MI)
        ov = oracle[(oracle["split"] == "valid")
                    & (oracle["best_target_flat"] >= 0)].reset_index(drop=True)
        ts = pd.DatetimeIndex(ov["ts"])
        y = ov["best_target_flat"].to_numpy().astype(int)

        rank_tsv = MO_REPORTS / f"oracle_mi_{tf}_D20_valid.tsv"
        rank = pd.read_csv(rank_tsv, sep="\t")
        top13 = [f for f in rank["feature"].tolist() if f in feats.columns][:13]
        base = feats[top13].reindex(ts).to_numpy(np.float64)

        # 模態特徵取「TF bar 收盤時刻」已知值(決策時點 = bar close,同 V4 特徵含 bar τ)
        bar_close_ts = ts + pd.Timedelta(tf) - pd.Timedelta("1min")
        M = mod_1m.reindex(bar_close_ts, method="ffill").to_numpy(np.float64)

        rng = np.random.default_rng(0)
        rows = []
        for j, name in enumerate(mod_1m.columns):
            mi, n = single_mi(M[:, j], y, rng)
            rows.append({"feature": name, "n": n, "mi": mi})
        sing = pd.DataFrame(rows).sort_values("mi", ascending=False)
        sing.to_csv(REPORTS / f"{modality}_single_mi_{tf}_valid.tsv", sep="\t",
                    index=False, float_format="%.5f")
        print(sing.head(4).to_string(index=False))

        jd = joint_delta(base, M, y, seed=0)
        v = verdict_of(jd["dmi_excess"], jd["n_valid"])
        best = sing.iloc[0]
        append_result({"modality": modality, "tf": tf, "split": "valid",
                       "n_valid": jd["n_valid"],
                       "best_single_feat": best["feature"],
                       "best_single_mi": best["mi"],
                       "mi_joint_base": jd["mi_base"], "mi_joint_aug": jd["mi_aug"],
                       "dmi": jd["dmi"], "dmi_null_mean": jd["null_mean"],
                       "dmi_null_max": jd["null_max"],
                       "dmi_excess": jd["dmi_excess"], "verdict": v})
        print(f"  joint base={jd['mi_base']:.5f} aug={jd['mi_aug']:.5f} "
              f"dmi={jd['dmi']:+.5f} null_mean={jd['null_mean']:+.5f} "
              f"excess={jd['dmi_excess']:+.5f} n={jd['n_valid']:,} → {v}")


# ---------------------------------------------------------------- smoke

def cmd_smoke() -> int:
    print("=== S0 smoke(design §6)===")
    o = load_oracle_1min("valid")
    y = o["best_target_flat"].to_numpy().astype(int)
    base, names = load_baseline13(o["bar_idx"].to_numpy())
    rng = np.random.default_rng(0)

    # 錨1:RSI_100 單獨 MI = 0.0135 ± 25%
    j = names.index("RSI_100")
    mi_rsi, n = single_mi(base[:, j], y, rng)
    ok1 = abs(mi_rsi - 0.013513) / 0.013513 <= 0.25
    print(f"[1] RSI_100 single MI = {mi_rsi:.5f} (n={n:,}) vs 0.01351 ±25% → "
          f"{'PASS' if ok1 else 'FAIL'}")

    # 錨3a:KSG 單特徵 vs mutual_info_classif 比值 ∈ [0.5, 2]
    sel = np.random.default_rng(0).choice(len(y), min(N_SUB, len(y)), replace=False)
    mi_ksg = ksg_mi_cd(base[sel][:, [j]], y[sel], seed=0)
    ratio = mi_ksg / max(mi_rsi, 1e-9)
    ok3a = 0.5 <= ratio <= 2.0
    print(f"[3a] KSG(RSI_100) = {mi_ksg:.5f}, ratio={ratio:.2f} vs classif → "
          f"{'PASS' if ok3a else 'FAIL'}")

    # 錨3b:純噪音 8 條 ΔMI_excess < 0.01
    noise = np.random.default_rng(1).standard_normal((len(y), 8))
    jd = joint_delta(base, noise, y, seed=0)
    ok3b = abs(jd["dmi_excess"]) < 0.01
    print(f"[3b] noise-8 dmi={jd['dmi']:+.5f} null_mean={jd['null_mean']:+.5f} "
          f"excess={jd['dmi_excess']:+.5f} → {'PASS' if ok3b else 'FAIL'}")

    # 錨2:1D best_mi = 0.05911 ± 1e-3(oracle_mi_tf 原機制,不寫舊 campaign 檔)
    omt = _omt()
    df_1d = omt.load_resampled("1D")
    D_MI, build_features, mi_per_feature, oracle_best_target = (
        omt.D_MI, omt.build_features, omt.mi_per_feature, omt.oracle_best_target)
    feats = build_features(df_1d, "1D")
    oracle = oracle_best_target(df_1d, D_MI)
    ov = oracle[oracle["split"] == "valid"].reset_index(drop=True)
    mi_1d = mi_per_feature(feats, ov)
    best_1d = mi_1d["mi"].max(skipna=True)
    ok2 = abs(best_1d - 0.05911) <= 1e-3
    print(f"[2] 1D best_mi = {best_1d:.5f} vs 0.05911 ±1e-3 → "
          f"{'PASS' if ok2 else 'FAIL'}")

    all_ok = ok1 and ok2 and ok3a and ok3b
    pd.DataFrame([{"anchor": "rsi100_single", "value": mi_rsi, "pass": ok1},
                  {"anchor": "1d_best_mi", "value": best_1d, "pass": ok2},
                  {"anchor": "ksg_ratio", "value": ratio, "pass": ok3a},
                  {"anchor": "noise8_dmi_excess", "value": jd["dmi_excess"],
                   "pass": ok3b}]).to_csv(
        CAMP / "results_smoke.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"\nSMOKE {'ALL PASS' if all_ok else 'FAIL — 停止'}")
    return 0 if all_ok else 1


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("fetch-m1")
    p1.add_argument("--ip", default=M1_IP_DEFAULT)
    sub.add_parser("fetch-m3")
    sub.add_parser("build-m2")
    sub.add_parser("smoke")
    pg = sub.add_parser("gate")
    pg.add_argument("--modality", required=True, choices=["m1", "m2", "m3"])
    pg.add_argument("--tfs", nargs="*", default=None,
                    help="高 TF 掃描(僅 m1/m3;預設 design §4 凍結組)")
    pg.add_argument("--split", default="valid", choices=["train", "valid"])
    args = ap.parse_args()

    if args.cmd == "fetch-m1":
        return cmd_fetch_m1(args.ip)
    if args.cmd == "fetch-m3":
        return cmd_fetch_m3()
    if args.cmd == "build-m2":
        return cmd_build_m2()
    if args.cmd == "smoke":
        return cmd_smoke()
    if args.cmd == "gate":
        gate_1min(args.modality, args.split)
        if args.modality == "m1":
            gate_htf("m1", args.tfs if args.tfs else ["4h", "6h", "12h", "1D"])
        elif args.modality == "m3" and args.tfs != []:
            gate_htf("m3", args.tfs if args.tfs else ["1D"])
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
