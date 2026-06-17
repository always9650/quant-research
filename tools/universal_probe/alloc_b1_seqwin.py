"""cross_asset_alloc B1 — 連續日線時序窗 (time_freq) sweep：3D→2D flatten 餵 GBDT。

延伸 cae_015（堆疊過去 K 個 *rebalance* 快照，稀疏、每 H=20 日一格）：本工具改用「最近
time_freq 個 *連續日線 bar*」（密集、逐日）的 V3 特徵列堆疊，模仿真實 MultiTargetEnv 的
slide_window（單位 = 日線 bar），並放大窗長做更嚴謹的驗證。

  每個 (rebalance t, 標的 a) 樣本 → 取 a 在 union 日曆上 t 往前 time_freq 個連續 bar 的
  V3 特徵 → 3D（樣本, time_freq, 109 特徵）→ flatten 2D（樣本, time_freq×109 + 3 xs）餵 HistGBR。
  （GBDT 只能吃 2D，flatten 是標準做法。）

sweep time_freq ∈ {1, 5, 10, 20}；time_freq=1 即現況 snapshot（重現 cae_009 baseline）。

判讀（noise floor 0.10 + 跨設定一致性，勿單點 cherry-pick）：
  - Δ/IC 隨 time_freq 升 → 連續時序窗有料（snapshot 漏訊號，序列 RL 值得建）→ 可能推翻 cae_015。
  - 持平/下降（過擬合）→ V3 多尺度特徵已吸收時序，snapshot 充分（確證 cae_015 / L-CAA09）。

frozen 模式（--frozen TF）：對贏家 time_freq 在 test≥2024-01 跑單次 OOS，附完整指標
（Sharpe/Sortino/年化/MaxDD/日勝率/fold勝率）+ buy-and-hold 大盤對照（恆多等權）分 alpha/beta。

執行：
  uv run python tools/universal_probe/alloc_b1_seqwin.py [--pv v3]           # sweep
  uv run python tools/universal_probe/alloc_b1_seqwin.py --pv v3 --frozen 1  # 贏家 frozen
輸出：autoresearch/cross_asset_alloc/cae_alloc_016_seqwin_{pv}.tsv（+ frozen 子表）+ console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_a1_supervised import sharpe  # noqa: E402
from tools.universal_probe.alloc_a1_features import build_feature_panels  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import softmax_weights, portfolio_from_weights, XS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
W, V, TAU = 48, 6, 1.5
TIME_FREQS = [1, 5, 10, 20]
TEST_START = pd.Timestamp("2024-01-01")
BPY = 252


# ───────────────────────── 序列窗特徵建構 ─────────────────────────
def build_seqwin_df(meta: pd.DataFrame, panels: dict, feat_cols: list, union_idx, tf: int):
    """每個 (date, sym) 樣本取往前 tf 個連續日線 bar 的 V3 特徵 flatten。

    回傳 (df, feats)：df 含 meta（date/sym/dir/fwd_radj/xs）+ tf×len(feat_cols) flatten 特徵欄。
    flatten 順序 b0=最舊 … b{tf-1}=當前 bar；窗不足（往前不夠 tf 根）的樣本剔除。
    """
    pos_of = {d: i for i, d in enumerate(union_idx)}
    panel_arr = {sym: panels[sym][feat_cols].to_numpy(dtype=np.float32) for sym in panels}
    seq_cols = [f"{c}__b{j}" for j in range(tf) for c in feat_cols]  # b0..b{tf-1} 各 109

    keep_meta, X = [], []
    for row in meta.itertuples(index=False):
        sym = row.sym
        p = pos_of.get(row.date)
        if p is None or p - tf + 1 < 0 or sym not in panel_arr:
            continue
        win = panel_arr[sym][p - tf + 1: p + 1]   # (tf, 109)，時間遞增
        if win.shape[0] != tf:
            continue
        X.append(win.reshape(-1))                 # b0..b{tf-1} flatten
        keep_meta.append((row.date, row.sym, row.dir, row.fwd_radj,
                          row.rank_mom, row.rank_absmom, row.rank_vol))
    Xarr = np.asarray(X, dtype=np.float32)
    df = pd.DataFrame(keep_meta, columns=["date", "sym", "dir", "fwd_radj",
                                          "rank_mom", "rank_absmom", "rank_vol"])
    df = pd.concat([df, pd.DataFrame(Xarr, columns=seq_cols, index=df.index)], axis=1)
    feats = seq_cols + XS
    return df, feats


# ───────────────────────── walk-forward 工具 ─────────────────────────
def _fit_folds(df, feats, reb_dates, W, V, start_idx=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    folds = []
    i = W if start_idx is None else start_idx
    while i + V <= len(reb_dates):
        tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
        tr = df[df.date.isin(tr_d)]; va = df[df.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            m.fit(tr[feats], tr.fwd_radj)
            folds.append((va_d, va.assign(score=m.predict(va[feats]))))
        i += V
    return folds


def _eq_fn(g):
    return list(zip(g.sym, g.dir, np.full(len(g), 1.0 / len(g))))


def _tilt_fn(g, tau):
    sc = g.score.to_numpy()
    z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
    return list(zip(g.sym, g.dir, softmax_weights(z, tau)))


def _series(folds, fn, close, ret, is_crypto, lo, hi):
    wd = {}
    for _, va in folds:
        for t in sorted(va.date.unique()):
            wd[t] = fn(va[va.date == t])
    return portfolio_from_weights(wd, close, ret, is_crypto, lo, hi)


def _fold_winrate(folds, close, ret, is_crypto, tau):
    win = []
    for va_d, va in folds:
        flo = pd.Timestamp(va_d[0]) + pd.Timedelta(days=1); fhi = pd.Timestamp(va_d[-1])
        ef = {t: _eq_fn(va[va.date == t]) for t in sorted(va.date.unique())}
        tf = {t: _tilt_fn(va[va.date == t], tau) for t in sorted(va.date.unique())}
        se = sharpe(portfolio_from_weights(ef, close, ret, is_crypto, flo, fhi))
        sm = sharpe(portfolio_from_weights(tf, close, ret, is_crypto, flo, fhi))
        if not (np.isnan(se) or np.isnan(sm)):
            win.append(sm > se)
    return np.mean(win) * 100 if win else np.nan


# ───────────────────────── 完整指標 + buy&hold ─────────────────────────
def full_metrics(series):
    s = series.dropna()
    if len(s) < 2:
        return {k: np.nan for k in ("sharpe", "sortino", "ann", "maxdd", "daily_win")}
    mean, sd = s.mean(), s.std(ddof=1)
    dn = s[s < 0]
    dd_sd = np.sqrt((dn ** 2).mean()) if len(dn) else np.nan
    cum = (1 + s).cumprod(); peak = cum.cummax()
    maxdd = float(((cum - peak) / peak).min() * 100)
    return {
        "sharpe": float(mean / sd * np.sqrt(BPY)) if sd > 1e-12 else np.nan,
        "sortino": float(mean / dd_sd * np.sqrt(BPY)) if dd_sd and dd_sd > 1e-12 else np.nan,
        "ann": float(mean * BPY * 100), "maxdd": maxdd,
        "daily_win": float((s > 0).mean() * 100),
    }


def buy_and_hold(close, ret, lo, hi):
    """恆多等權 buy-and-hold：每日對所有有效標的等權做多（無任何擇時）。"""
    span = ret[(ret.index >= lo) & (ret.index <= hi)]
    return span.mean(axis=1, skipna=True)


# ───────────────────────── sweep 主流程 ─────────────────────────
def run_sweep(meta, panels, feat_cols, close, ret, is_crypto, pv):
    print(f"=== B1 連續日線時序窗 sweep（{pv}）time_freq∈{TIME_FREQS} | W={W} V={V} τ={TAU} ===")
    print("對照：time_freq=1 應重現 cae_009 snapshot Δ≈+0.128。\n")
    from scipy.stats import spearmanr
    rows = []
    for tf in TIME_FREQS:
        df, feats = build_seqwin_df(meta, panels, feat_cols, close.index, tf)
        reb_dates = sorted(df.date.unique())
        folds = _fit_folds(df, feats, reb_dates, W, V)
        lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
        hi = pd.Timestamp(folds[-1][0][-1])
        allva = pd.concat([va for _, va in folds])
        ic = spearmanr(allva.score, allva.fwd_radj).correlation
        S_t = sharpe(_series(folds, lambda g: _tilt_fn(g, TAU), close, ret, is_crypto, lo, hi))
        S_eq = sharpe(_series(folds, _eq_fn, close, ret, is_crypto, lo, hi))
        wr = _fold_winrate(folds, close, ret, is_crypto, TAU)
        delta = S_t - S_eq
        print(f"time_freq={tf:>2} (nfeat={len(feats):4d}, samples={len(df):4d}) | "
              f"tilt={S_t:+.3f} equal={S_eq:+.3f} Δ={delta:+.3f} | "
              f"valid IC={ic:+.4f} | fold勝率={wr:.0f}%")
        rows.append({"time_freq": tf, "n_feat": len(feats), "n_samples": len(df),
                     "tilt_sharpe": round(S_t, 3), "equal_sharpe": round(S_eq, 3),
                     "delta": round(delta, 3), "valid_ic": round(ic, 4),
                     "fold_winrate_pct": round(wr, 0)})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_016_seqwin_{pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_016_seqwin_{pv}.tsv")
    print("判讀：Δ/IC 隨 time_freq 升且過 floor 0.10 → 時序窗有料(序列RL值得建)；"
          "持平/降→V3多尺度已吸收,snapshot充分(確證cae_015/L-CAA09)。")
    return rows


# ───────────────────────── frozen 主流程 ─────────────────────────
def run_frozen(meta, panels, feat_cols, close, ret, is_crypto, pv, tf):
    print("=" * 80)
    print(f"  FROZEN TEST — 序列窗 time_freq={tf}（test ≥ {TEST_START.date()}，單次評估）")
    print(f"  預註冊：W={W} τ={TAU}（沿用冠軍鎖定設定）+ buy-and-hold 大盤對照")
    print("=" * 80)
    df, feats = build_seqwin_df(meta, panels, feat_cols, close.index, tf)
    reb_dates = sorted(df.date.unique())
    start = next((i for i, t in enumerate(reb_dates) if pd.Timestamp(t) >= TEST_START), None)
    if start is None:
        print("無 test fold"); return []
    folds = _fit_folds(df, feats, reb_dates, W, V, start_idx=start)
    if not folds:
        print("無有效 fold"); return []
    lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi = pd.Timestamp(folds[-1][0][-1])
    tilt_s = _series(folds, lambda g: _tilt_fn(g, TAU), close, ret, is_crypto, lo, hi)
    eq_s = _series(folds, _eq_fn, close, ret, is_crypto, lo, hi)
    bh_s = buy_and_hold(close, ret, lo, hi)
    wr = _fold_winrate(folds, close, ret, is_crypto, TAU)

    mt, me, mb = full_metrics(tilt_s), full_metrics(eq_s), full_metrics(bh_s)
    span = f"{lo.date()}→{hi.date()}"
    delta = mt["sharpe"] - me["sharpe"]
    go = delta > 0.10 and wr > 50
    print(f"\n  span {span}, {len(folds)} folds, fold勝率={wr:.0f}%\n")
    hdr = f"  {'策略':<26}{'Sharpe':>9}{'Sortino':>9}{'年化%':>9}{'MaxDD%':>9}{'日勝率%':>9}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for name, m in [(f"序列窗 tilt(tf={tf})", mt), ("equal-weight TSMOM(gate)", me),
                    ("buy&hold 恆多等權(大盤)", mb)]:
        print(f"  {name:<26}{m['sharpe']:>9.3f}{m['sortino']:>9.3f}"
              f"{m['ann']:>9.1f}{m['maxdd']:>9.1f}{m['daily_win']:>9.1f}")
    print(f"\n  Δ(tilt−equal)={delta:+.3f}  判定：{'★★ GO ★★' if go else 'NoGo'} (門檻 Δ>0.10 且 fold勝率>50%)")
    print(f"  alpha/beta：tilt Sharpe {mt['sharpe']:+.3f} vs buy&hold {mb['sharpe']:+.3f} "
          f"→ {'勝大盤(疑似alpha)' if mt['sharpe'] > mb['sharpe'] else '輸大盤(報酬主為beta)'}")

    rows = []
    for name, m in [("seqwin_tilt", mt), ("equal_tsmom", me), ("buyhold", mb)]:
        rows.append({"strategy": name, "time_freq": tf, "span": span, "n_folds": len(folds),
                     "sharpe": round(m["sharpe"], 3), "sortino": round(m["sortino"], 3),
                     "ann_pct": round(m["ann"], 1), "maxdd_pct": round(m["maxdd"], 1),
                     "daily_win_pct": round(m["daily_win"], 1),
                     "fold_winrate_pct": round(wr, 0) if name == "seqwin_tilt" else None,
                     "delta_vs_equal": round(delta, 3) if name == "seqwin_tilt" else None,
                     "GO": bool(go) if name == "seqwin_tilt" else None})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_016_frozen_tf{tf}_{pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_016_frozen_tf{tf}_{pv}.tsv")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    ap.add_argument("--frozen", type=int, default=None, help="對指定 time_freq 跑 frozen test")
    args = ap.parse_args()

    with open(OUT / f"_a1_samples_{args.pv}.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    meta = samples[samples.fwd_radj.notna()].copy()

    print(f"building {args.pv} feature panels for {len(close.columns)} symbols ...")
    panels, panel_feat_cols = build_feature_panels(args.pv, close.index)
    # 對齊 feat_cols（pickle 與 panel 應一致）
    feat_cols = [c for c in feat_cols if c in panel_feat_cols]
    print(f"  feat_cols={len(feat_cols)}\n")

    if args.frozen is not None:
        run_frozen(meta, panels, feat_cols, close, ret, is_crypto, args.pv, args.frozen)
    else:
        run_sweep(meta, panels, feat_cols, close, ret, is_crypto, args.pv)


if __name__ == "__main__":
    main()
