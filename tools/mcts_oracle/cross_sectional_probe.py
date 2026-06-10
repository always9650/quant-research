"""Cross-sectional probe（gate 006-b）— 跨標的橫斷面是否帶來新方向 edge？

(a) pooled 證實 majors 同類型 OHLCV 無新訊號、池化只助泛化。(b) 測**真正的新資訊源**：
跨標的**同時刻**橫斷面特徵（相對強弱/領先-落後/廣度/離散度）——任何單一標的 OHLCV 都沒有。
這是 closure Tier-1（cross-asset）的第一步。

目標：預測 BTC 的 dp_solver 方向最優動作。觀察 A/B：
  baseline = BTC v5 only
  augmented = BTC v5 + CS（cross-sectional）特徵
walk-forward eval BTC valid，看 CS 是否抬升 gross edge / dir_hit / 破成本牆。

對齊：core5 = BTC,ETH,BNB,XRP,ADA（dev 共同 1.92M bars，2018-05 起）。各標的 close
reindex 到 BTC 時間網格 + ffill（保 BTC 完整序列，小 gap 補上一價→該 bar 報酬 0）。

CS 特徵（causal，只用 ≤t）：
  CS_RelStr_{w}   BTC w-bar log-ret − 籃子平均（相對強弱）
  CS_Rank_{w}     BTC w-bar ret 在 universe 的百分位 [0,1]
  CS_Breadth_{w}  籃子 w-bar ret > 0 的比例
  CS_Disp_{w}     橫斷面 w-bar ret 標準差
  CS_BasketMom_{w} 籃子平均 w-bar ret（領先-落後 / 共同因子）
  CS_BasketLag_{k} 籃子平均 1-bar ret 滯後 k（籃子是否領先 BTC）

執行：
  uv run --active python tools/mcts_oracle/cross_sectional_probe.py --ds 60 240 --folds 4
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
from tools.mcts_oracle.sequence_joint_probe import run_gbdt, NON_FEAT
from tools.mcts_oracle.sequence_joint_probe_wf import walk_forward_blocks

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_v5_bigwindow" / "reports"
DEV_END = pd.Timestamp("2022-01-01")
UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
CS_WINS = [5, 30, 240]
CS_LAGS = [1, 5, 30]


def load_close(symbol: str) -> pd.Series:
    a = np.load(REPO_ROOT / "Datas" / f"{symbol}_1min.npy", mmap_mode="r")
    t = pd.to_datetime(np.asarray(a[:, 0]), unit="s")
    c = pd.Series(np.asarray(a[:, 4], float), index=t)
    return c[c.index < DEV_END]


def build_btc_v5():
    a = np.load(REPO_ROOT / "Datas" / "BTCUSDT_1min.npy", mmap_mode="r")
    t = pd.to_datetime(np.asarray(a[:, 0]), unit="s")
    df = pd.DataFrame({"Date": t, "Open": np.asarray(a[:, 1], float),
                       "High": np.asarray(a[:, 2], float), "Low": np.asarray(a[:, 3], float),
                       "Close": np.asarray(a[:, 4], float), "Volume": np.asarray(a[:, 5], float)})
    df = df[df["Date"] < DEV_END].reset_index(drop=True)
    hp = Hyperparameters()
    hp.data.processor_version = "v5"; hp.data.enable_data_volume = True
    hp.data.enable_mtf_broadcast = False; hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    out = RealTimeDataProcessorV5(hp=hp).process(df)
    feat = [c for c in out.columns if c not in NON_FEAT]
    return out["Date"].to_numpy(), out["Close"].to_numpy(float), out[feat].to_numpy(np.float32), feat


def build_cs_features(btc_dates: np.ndarray, universe: list[str] | None = None,
                      live_mask: bool = False, residualize: bool = False,
                      beta_window: int = 1440, shuffle_offset: int = 0,
                      per_symbol_lag: bool = False, lag_scan: list[int] | None = None,
                      lead_window: int = 5
                      ) -> tuple[np.ndarray, list[str]]:
    """在 BTC 處理後的時間網格上算 CS 特徵。

    universe: 參與橫斷面的標的（須含 BTCUSDT）；None → core5 預設。
    live_mask: False（預設，舊行為）= 上市前 bfill 首價（報酬 0，會稀釋 breadth/disp）；
               True = 上市前保留 NaN，CS 統計（mean/std/rank/breadth）只跨「當下在世」標的，
               避免異質歷史長度的回填 artifact。core5 全程在世時兩者等價。
    residualize: True（A2）= 先對各標的做 rolling-beta 回歸剔除等權市場共因子，CS 特徵改建在
               **殘差（idiosyncratic alpha）** 上而非原始報酬。用於裁決「006b 增益是共因子 beta
               還是真 cross-asset alpha」——若 lift 在殘差上崩掉，增益來自 market-beta（regime-fragile）。
               beta_s(t) 用 [t-1-w, t-1] 視窗估計（shift(1) 嚴格 causal），殘差 = r_s − beta_s·m。
    shuffle_offset: >0（null）= 把整塊 CS 特徵沿時間軸 circular roll 此 offset，破壞與標籤/未來報酬的
               時間對齊，但保留每欄邊際分布與自相關。用於 null：若 MI_LB lift 在錯位後仍存在，
               代表 lift 是 GBDT 拿額外欄位的自由度 artifact 而非真實時間相依。
    per_symbol_lag: True（A3）= 除了 basket 平均的 lead-lag，另加**逐標的**（排除 BTC）的領先動能
               特徵 CS_LeadRet_{s}_{k} = 標的 s 的 lead_window-bar 報酬滯後 k bars。basket 平均會把
               「哪個 alt 領先 BTC」的方向資訊平均掉；逐標的細掃 lag 找真正領先者，目標抬 gross edge。
    lag_scan: 逐標的 lead-lag 掃描的滯後 k 列表；None → [1,3,5,10,20,30]。
    lead_window: 領先動能視窗（bars），預設 5。
    """
    if lag_scan is None:
        lag_scan = [1, 3, 5, 10, 20, 30]
    universe = universe or UNIVERSE
    assert "BTCUSDT" in universe, "universe 必須包含 BTCUSDT（被預測標的）"
    grid = pd.DatetimeIndex(btc_dates)
    # 各標的 close 對齊 grid + ffill（上市後缺口補上一價）
    closes = {}
    for s in universe:
        c = load_close(s).reindex(grid).ffill()
        if not live_mask:
            c = c.bfill()  # 上市前回填首價（舊行為）
        closes[s] = c
    logc = pd.DataFrame({s: np.log(closes[s]) for s in universe}, index=grid)
    r1 = logc.diff()  # 1-bar log return per symbol

    if residualize:
        # 等權市場共因子（skipna 跨在世標的）
        m = r1.mean(axis=1)
        mp = max(beta_window // 4, 50)
        em = m.rolling(beta_window, min_periods=mp).mean()
        var_m = m.rolling(beta_window, min_periods=mp).var().replace(0.0, np.nan)
        beta = {}
        for s in universe:
            e_rsm = (r1[s] * m).rolling(beta_window, min_periods=mp).mean()
            e_rs = r1[s].rolling(beta_window, min_periods=mp).mean()
            beta[s] = ((e_rsm - e_rs * em) / var_m)
        beta = pd.DataFrame(beta, index=grid)
        # 嚴格 causal：beta 用至 t-1 的視窗，套在 m(t) 上；殘差 = idiosyncratic return
        base_ret = r1 - beta.shift(1).mul(m, axis=0)
    else:
        base_ret = r1  # 原始報酬（logc.diff(w) == base_ret.rolling(w).sum()，等價舊行為）

    feats = {}
    for w in CS_WINS:
        Rw = base_ret.rolling(w).sum()  # w-bar（殘差或原始）報酬 per symbol
        n_live = Rw.notna().sum(axis=1).clip(lower=1)  # 當下在世標的數
        basket_mean = Rw.mean(axis=1)  # skipna
        feats[f"CS_RelStr_{w}"] = Rw["BTCUSDT"] - basket_mean
        feats[f"CS_Rank_{w}"] = Rw.rank(axis=1, pct=True)["BTCUSDT"] * 2 - 1
        feats[f"CS_Breadth_{w}"] = (Rw > 0).sum(axis=1) / n_live * 2 - 1  # 在世標的中 >0 比例
        feats[f"CS_Disp_{w}"] = Rw.std(axis=1)
        feats[f"CS_BasketMom_{w}"] = basket_mean
    for k in CS_LAGS:
        feats[f"CS_BasketLag_{k}"] = base_ret.mean(axis=1).shift(k)
    if per_symbol_lag:
        # 逐標的（排除 BTC）領先動能：s 的 lead_window-bar 報酬滯後 k → 找領先 BTC 者
        for s in universe:
            if s == "BTCUSDT":
                continue
            lead = base_ret[s].rolling(lead_window).sum()
            for k in lag_scan:
                feats[f"CS_LeadRet_{s}_{k}"] = lead.shift(k)
    cs = pd.DataFrame(feats, index=grid).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    names = list(cs.columns)
    X = cs.to_numpy(np.float32)
    if shuffle_offset:
        X = np.ascontiguousarray(np.roll(X, int(shuffle_offset), axis=0))  # null：破壞時間對齊
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=int, nargs="+", default=[60, 240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--universe", type=str, nargs="+", default=UNIVERSE,
                    help="參與橫斷面的標的（須含 BTCUSDT）；預設 core5")
    ap.add_argument("--cs-live-mask", action="store_true",
                    help="上市前保留 NaN、CS 統計只跨在世標的（異質歷史長度建議開）")
    ap.add_argument("--cs-residualize", action="store_true",
                    help="A2：CS 特徵建在 rolling-beta 殘差（剔市場共因子）上，裁決 alpha vs beta")
    ap.add_argument("--beta-window", type=int, default=1440, help="rolling-beta 估計視窗（bars）")
    ap.add_argument("--cs-shuffle-offset", type=int, default=0,
                    help="null：CS 特徵沿時間 circular roll 此 offset，破壞與標籤對齊（保留邊際/自相關）")
    ap.add_argument("--cs-per-symbol-lag", action="store_true",
                    help="A3：加逐標的（排除 BTC）領先動能 CS_LeadRet_{s}_{k}，找領先 BTC 者")
    ap.add_argument("--lag-scan", type=int, nargs="+", default=[1, 3, 5, 10, 20, 30],
                    help="逐標的 lead-lag 掃描的滯後 k 列表")
    ap.add_argument("--lead-window", type=int, default=5, help="領先動能視窗（bars）")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR),
                    help="結果 TSV 輸出目錄（預設舊 campaign reports/，可指向新 campaign）")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sjp.BARS_PER_YEAR_1MIN = 365.25 * 24 * 60

    print("building BTC v5 + CS features ...")
    print(f"  universe={args.universe}  live_mask={args.cs_live_mask}  "
          f"residualize={args.cs_residualize}  shuffle_offset={args.cs_shuffle_offset}  "
          f"per_symbol_lag={args.cs_per_symbol_lag} lag_scan={args.lag_scan}")
    dates, close, Xb, featb = build_btc_v5()
    Xcs, featcs = build_cs_features(dates, args.universe, args.cs_live_mask,
                                    args.cs_residualize, args.beta_window, args.cs_shuffle_offset,
                                    args.cs_per_symbol_lag, args.lag_scan, args.lead_window)
    Xaug = np.ascontiguousarray(np.concatenate([Xb, Xcs], axis=1))
    print(f"  BTC v5 feat={len(featb)}  CS feat={len(featcs)} ({featcs})")
    print(f"  bars={len(close):,}")
    folds = walk_forward_blocks(len(close), args.folds)

    rows = []
    for D in args.ds:
        acc = {"baseline": [], "augmented": []}
        for tr_idx, va_idx in folds:
            ytr = solve_dp(close[tr_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            yva = solve_dp(close[va_idx], D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
            if (yva >= 0).sum() < 500 or (ytr >= 0).sum() < 5000:
                continue
            acc["baseline"].append(run_gbdt(Xb[tr_idx], ytr, Xb[va_idx], yva, D, close, va_idx, args))
            acc["augmented"].append(run_gbdt(Xaug[tr_idx], ytr, Xaug[va_idx], yva, D, close, va_idx, args))
        if not acc["baseline"]:
            continue
        agg = {}
        for mode in ("baseline", "augmented"):
            agg[mode] = {k: float(np.median([r[k] for r in acc[mode]]))
                         for k in ["mi_lb", "balanced_acc", "sharpe_gross", "sharpe_net", "sig_pvalue"]}
        r = {"D": D, "n_folds": len(acc["baseline"])}
        for k in ["mi_lb", "balanced_acc", "sharpe_gross", "sharpe_net", "sig_pvalue"]:
            r[f"{k}_base"] = agg["baseline"][k]; r[f"{k}_aug"] = agg["augmented"][k]
            r[f"{k}_delta"] = agg["augmented"][k] - agg["baseline"][k]
        rows.append(r)
        print(f"\n  [D={D}] eval BTC valid (median across {r['n_folds']} folds):")
        print(f"    baseline  MI_LB={r['mi_lb_base']:+.4f} bal_acc={r['balanced_acc_base']:.4f} "
              f"gross={r['sharpe_gross_base']:+.2f} net={r['sharpe_net_base']:.1f} sig_p={r['sig_pvalue_base']:.3g}")
        print(f"    augmented MI_LB={r['mi_lb_aug']:+.4f} bal_acc={r['balanced_acc_aug']:.4f} "
              f"gross={r['sharpe_gross_aug']:+.2f} net={r['sharpe_net_aug']:.1f} sig_p={r['sig_pvalue_aug']:.3g}")
        print(f"    Δ(aug-base) MI_LB={r['mi_lb_delta']:+.4f} bal_acc={r['balanced_acc_delta']:+.4f} "
              f"gross={r['sharpe_gross_delta']:+.2f} net={r['sharpe_net_delta']:+.1f}")

    df = pd.DataFrame(rows)
    out = out_dir / "cross_sectional_results.tsv"
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定：augmented gross/dir/MI_LB 顯著 > baseline 且超 fold noise → CS 帶來新方向 edge；")
    print("     net 轉正或大幅縮負 → 值得投 RL。持平 → 橫斷面在 1min 亦無足夠 edge。")


if __name__ == "__main__":
    main()
