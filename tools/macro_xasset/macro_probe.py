"""Macro cross-asset probe（btcusdt_1hour macro_xasset Phase A）。

baseline(BTC v5@1h) vs augmented(+macro lead-lag 特徵)，dp_solver 標籤 + GBDT +
walk-forward，測 macro 資產（NQ/ES/GC/DXY/EURUSD/IXIC/TNX）能否抬 BTC 方向 **gross** edge。
方法學沿 cross_asset saga（sequence_joint_probe_wf / cross_sectional_probe /
confidence_gate_xsec），重用其函式；差異：

  1. **session live-mask**：macro 收盤/週末 → NaN（不 ffill 跨 session）；特徵附
     `MX_{s}_live` flag，NaN→0 fill 由 GBDT 依 flag 分支。
  2. **causal 對齊**：macro bar 戳記為 open-time（exchange tz → UTC）；bar close ≈ stamp+1h。
     可用時點 = ceil(stamp 到整點) + `--avail-shift`（預設 1h，吸收 Yahoo ~15min 延遲 +
     非整點戳記）。特徵建在 macro **live-bar 軸**（rolling 跨 live bars，不跨 NaN）再放回網格。
  3. lead-lag 掃描：live 重疊時段上 spearman(macro 特徵 lag k, BTC fwd ret)，找領先結構。
  4. 1h 樣本小：fold 門檻降為 train≥2000 / valid≥300（1min 線 5000/500 會丟 fold）。

執行（mx_001 A1 股指族）：
  uv run python tools/macro_xasset/macro_probe.py --symbols NQ ES --ds 24 120 --folds 3 \
      --out-dir autoresearch/btcusdt_1hour_macro_xasset/reports --tag mx_001_nqes
τ-sweep + 成本解耦（最佳臂裁決）：
  ... --gate --taus 0.45 0.5 0.6 0.7 0.8 --exec-costs 0.0002 0.0003 0.0005 0.0007
null（P-METHO-03）：
  ... --shuffle-offset 1009
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5
from tools.mcts_oracle.dp_solver import solve_dp, FLAT
import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe import run_gbdt, economic_ceiling, NON_FEAT
from tools.mcts_oracle.sequence_joint_probe_wf import walk_forward_blocks
from tools.mcts_oracle.confidence_gate_probe import fold_proba

REPO_ROOT = Path(__file__).resolve().parents[2]
BTC_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1hour.npy"
MACRO_DIR = REPO_ROOT / "Datas" / "external" / "macro"
BARS_PER_YEAR_1H = 365.25 * 24

MX_WINS = [1, 4, 24]          # live-bar 報酬視窗
MX_FEAT_LAGS = [0, 1, 3, 6]   # GBDT 特徵滯後（live bars；0 = 最新可用 bar）
MX_SCAN_LAGS = [0, 1, 2, 3, 6, 12, 24]   # lead-lag IC 掃描
BTC_FWD_HORIZONS = [1, 4, 24]


def build_btc_v5_1h() -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """BTC v5 特徵在全歷史 1h 上計算（warmup 不吃重疊區），caller 再切共同窗口。"""
    a = np.load(BTC_NPY, mmap_mode="r")
    df = pd.DataFrame({
        "Date": pd.to_datetime(np.asarray(a[:, 0]), unit="s"),
        "Open": np.asarray(a[:, 1], float), "High": np.asarray(a[:, 2], float),
        "Low": np.asarray(a[:, 3], float), "Close": np.asarray(a[:, 4], float),
        "Volume": np.asarray(a[:, 5], float)})
    hp = Hyperparameters()
    hp.data.processor_version = "v5"
    hp.data.enable_data_volume = True
    hp.data.enable_mtf_broadcast = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    out = RealTimeDataProcessorV5(hp=hp).process(df)
    feat = [c for c in out.columns if c not in NON_FEAT]
    return (out["Date"].to_numpy(), out["Close"].to_numpy(float),
            out[feat].to_numpy(np.float32), feat)


def load_macro_live(safe: str, avail_shift: int) -> pd.DataFrame:
    """讀 parquet → live-bar 軸特徵原料：UTC naive 可用時點 index + Close。

    可用時點 = ceil(open-stamp 到整點) + avail_shift 小時（bar close ≈ stamp+1h，
    決策在 BTC bar close = grid_t+1h → ceil(stamp) 已 causal；shift 再加保守緩衝）。
    """
    df = pd.read_parquet(MACRO_DIR / f"{safe}_1h.parquet")
    ts = pd.to_datetime(df["Datetime"]).dt.tz_convert("UTC").dt.tz_localize(None)
    avail = ts.dt.ceil("1h") + pd.Timedelta(hours=avail_shift)
    out = pd.DataFrame({"avail": avail, "Close": df["Close"].astype(float)})
    out = out.dropna().drop_duplicates("avail", keep="last").set_index("avail").sort_index()
    return out


def build_macro_features(grid: pd.DatetimeIndex, symbols: list[str],
                         avail_shift: int = 1, shuffle_offset: int = 0,
                         feat_lags: list[int] | None = None
                         ) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """macro 特徵：live-bar 軸計算 → 放回 BTC 網格（不 ffill 跨 session）。

    回傳 (X, names, live_close_df)；live_close_df 供 lead-lag 掃描（grid 上、NaN 表非 live）。
    shuffle_offset>0（null）：整塊特徵沿時間 circular roll，破壞對齊、保留邊際分布。
    """
    feat_lags = feat_lags or MX_FEAT_LAGS
    feats, live_close = {}, {}
    for s in symbols:
        m = load_macro_live(s, avail_shift)
        c = np.log(m["Close"])
        r1 = c.diff()                       # live-bar 報酬（reopen bar 含 gap 資訊，真實可見）
        per = {}
        for w in MX_WINS:
            per[f"MX_{s}_Ret{w}"] = r1.rolling(w).sum()
        per[f"MX_{s}_Vol24"] = r1.rolling(24).std()
        sma, sd = m["Close"].rolling(120).mean(), m["Close"].rolling(120).std()
        per[f"MX_{s}_Z120"] = (m["Close"] - sma) / sd.replace(0.0, np.nan)
        for name, ser in per.items():
            for k in feat_lags:
                feats[f"{name}_lag{k}"] = ser.shift(k).reindex(grid)  # 無 ffill：非 live → NaN
        live = pd.Series(1.0, index=m.index).reindex(grid).fillna(0.0)
        feats[f"MX_{s}_live"] = live
        live_close[s] = m["Close"].reindex(grid)
    mx = pd.DataFrame(feats, index=grid).replace([np.inf, -np.inf], np.nan)
    names = list(mx.columns)
    X = mx.fillna(0.0).to_numpy(np.float32)
    if shuffle_offset:
        X = np.ascontiguousarray(np.roll(X, int(shuffle_offset), axis=0))
    return X, names, pd.DataFrame(live_close, index=grid)


def leadlag_scan(grid: pd.DatetimeIndex, live_close: pd.DataFrame,
                 btc_close: np.ndarray, out_path: Path) -> pd.DataFrame:
    """live 重疊時段 spearman IC：macro Ret_w（lag k live bars）vs BTC fwd log-ret（h bars）。"""
    btc = pd.Series(np.log(btc_close), index=grid)
    rows = []
    for s in live_close.columns:
        c = np.log(live_close[s].dropna())
        r = {w: c.diff().rolling(w).sum() for w in MX_WINS}
        for w in MX_WINS:
            for k in MX_SCAN_LAGS:
                f = r[w].shift(k).reindex(grid)
                for h in BTC_FWD_HORIZONS:
                    fwd = btc.shift(-h) - btc
                    mask = f.notna() & fwd.notna()
                    n = int(mask.sum())
                    if n < 300:
                        continue
                    ic = float(f[mask].rank().corr(fwd[mask].rank()))
                    rows.append({"symbol": s, "w": w, "lag": k, "h": h, "n": n, "ic": ic})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("ic", key=lambda x: x.abs(), ascending=False)
        df.to_csv(out_path, sep="\t", index=False, float_format="%.5f")
        print(f"\n  lead-lag scan top10 (|IC|, live-only):")
        print(df.head(10).to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=str, nargs="+", default=["NQ", "ES"],
                    help="macro 資產族（對應 Datas/external/macro/{s}_1h.parquet）")
    ap.add_argument("--ds", type=int, nargs="+", default=[24, 120])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--avail-shift", type=int, default=1)
    ap.add_argument("--window-start", type=str, default="2024-01-18",
                    help="共同窗口起點（futures/DXY 1h 最早 2024-01-18）")
    ap.add_argument("--window-end", type=str, default=None, help="預設 BTC cache 終點")
    ap.add_argument("--min-train", type=int, default=2000)
    ap.add_argument("--min-valid", type=int, default=300)
    ap.add_argument("--shuffle-offset", type=int, default=0,
                    help="null：macro 特徵 circular roll，破壞時間對齊（P-METHO-03）")
    ap.add_argument("--skip-leadlag", action="store_true")
    ap.add_argument("--gate", action="store_true", help="τ-sweep confidence gate（成本解耦）")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.45, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--exec-costs", type=float, nargs="+", default=None,
                    help="gate 用執行成本列表（標籤固定 --cost；L-CA02 解耦）")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True, help="輸出檔前綴（如 mx_001_nqes）")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sjp.BARS_PER_YEAR_1MIN = BARS_PER_YEAR_1H  # economic_ceiling 年化因子覆寫為 1h

    print("building BTC v5 @1h (full history, then slice) ...")
    dates, close, Xb, featb = build_btc_v5_1h()
    grid_all = pd.DatetimeIndex(dates)
    w0 = pd.Timestamp(args.window_start)
    w1 = pd.Timestamp(args.window_end) if args.window_end else grid_all[-1]
    sel = (grid_all >= w0) & (grid_all <= w1)
    grid, close, Xb = grid_all[sel], close[sel], Xb[sel]
    print(f"  window {grid[0]} .. {grid[-1]}  bars={len(grid):,}  v5 feats={len(featb)}")

    print(f"building macro features: {args.symbols}  avail_shift={args.avail_shift}h "
          f"shuffle_offset={args.shuffle_offset}")
    Xm, featm, live_close = build_macro_features(grid, args.symbols, args.avail_shift,
                                                 args.shuffle_offset)
    Xaug = np.ascontiguousarray(np.concatenate([Xb, Xm], axis=1))
    live_frac = {s: float(live_close[s].notna().mean()) for s in args.symbols}
    print(f"  macro feats={len(featm)}  live coverage={live_frac}")

    if not args.skip_leadlag and not args.shuffle_offset:
        leadlag_scan(grid, live_close, close, out_dir / f"{args.tag}_leadlag.tsv")

    folds = walk_forward_blocks(len(close), args.folds)
    rows = []
    for D in args.ds:
        acc = {"baseline": [], "augmented": []}
        labels = []
        for tr_idx, va_idx in folds:
            ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            if (yva >= 0).sum() < args.min_valid or (ytr >= 0).sum() < args.min_train:
                continue
            labels.append((tr_idx, va_idx, ytr, yva))
            for name, Xc in (("baseline", Xb), ("augmented", Xaug)):
                m = run_gbdt(Xc[tr_idx], ytr, Xc[va_idx], yva, D, close, va_idx, args)
                acc[name].append(m)
                print(f"   [{name:9s} D={D} fold={len(acc[name])-1}] MI_LB={m['mi_lb']:.4f} "
                      f"bal_acc={m['balanced_acc']:.3f} gross={m['sharpe_gross']:+.2f} "
                      f"net={m['sharpe_net']:+.1f} sig_p={m['sig_pvalue']:.3g}")
        if not acc["baseline"]:
            continue
        r = {"D": D, "n_folds": len(acc["baseline"])}
        for k in ["mi_lb", "balanced_acc", "sharpe_gross", "sharpe_net", "sig_pvalue"]:
            for mode in ("baseline", "augmented"):
                v = np.array([x[k] for x in acc[mode]], float)
                r[f"{k}_{'base' if mode=='baseline' else 'aug'}"] = float(np.median(v))
                if mode == "augmented":
                    r[f"{k}_folds_aug"] = ";".join(f"{x:+.3f}" for x in v)
            r[f"{k}_delta"] = r[f"{k}_aug"] - r[f"{k}_base"]
        # gross-lift per-fold（硬 gate 1 的 fold-noise 判讀）
        gd = [a["sharpe_gross"] - b["sharpe_gross"]
              for a, b in zip(acc["augmented"], acc["baseline"])]
        r["gross_lift_folds"] = ";".join(f"{x:+.2f}" for x in gd)
        r["gross_lift_npos"] = f"{sum(1 for x in gd if x > 0)}/{len(gd)}"
        rows.append(r)
        print(f"  [D={D}] median Δ(aug-base): MI_LB={r['mi_lb_delta']:+.4f} "
              f"gross={r['sharpe_gross_delta']:+.2f} (folds {r['gross_lift_folds']} "
              f"pos {r['gross_lift_npos']}) net={r['sharpe_net_delta']:+.1f}")

        if args.gate and labels:
            exec_costs = args.exec_costs or [args.cost]
            for tr_idx, va_idx, ytr, yva in labels:
                for name, Xc in (("baseline", Xb), ("augmented", Xaug)):
                    maxp, pred = fold_proba(Xc[tr_idx], ytr, Xc[va_idx], yva, args.gbdt_iter)
                    for ec in exec_costs:
                        for t in args.taus:
                            gated = np.where(maxp > t, pred, FLAT).astype(np.int64)
                            e = economic_ceiling(gated, close, va_idx, ec, args.leverage, args.pratio)
                            rows_g = {"D": D, "model": name, "exec_cost": ec, "tau": t,
                                      "coverage": float((maxp > t).mean()), **e}
                            acc.setdefault("gate", []).append(rows_g)
            gdf = pd.DataFrame(acc["gate"])
            agg = (gdf.groupby(["D", "model", "exec_cost", "tau"])
                   .agg(net_med=("sharpe_net", "median"),
                        gross_med=("sharpe_gross", "median"),
                        cov_med=("coverage", "median"),
                        n_pos=("sharpe_net", lambda x: int((x > 0).sum())),
                        n=("sharpe_net", "size"),
                        net_iqr=("sharpe_net", lambda x: float(np.percentile(x, 75) - np.percentile(x, 25))))
                   .reset_index())
            gpath = out_dir / f"{args.tag}_gate_D{D}.tsv"
            agg.to_csv(gpath, sep="\t", index=False, float_format="%.5f")
            print(f"\n  [gate D={D}] wrote {gpath}")
            print(agg.to_string(index=False))

    df = pd.DataFrame(rows)
    out = out_dir / f"{args.tag}_probe.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n硬 gate：(1) augmented gross 顯著 > baseline 且超 fold noise（多數 fold lift>0）；"
          "(2) gate+exec-cost 下穩健 net>0 且 breakeven 明顯 >3bps。未過 → 禁進 Phase B。")


if __name__ == "__main__":
    main()
