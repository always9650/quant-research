"""crypto_universal Phase A2 (G2) — zero-shot universality：leave-one-symbol-out GBDT。

假設（design.md §2 G2）：若跨標的存在「結構性通則」，K−1 標的訓練的模型應能
zero-shot 轉移到從未見過的第 K 標的（net>0），且保留大部分 in-universe 強度。

Gate：held-out net@maker > 0 於多數標的（≥5/9）＋ transfer_ratio ≥ 0.7
  transfer_ratio = Σ held-out gross breakeven / Σ in-universe gross breakeven（pooled across folds）
  in-universe = 同一 train 窗、含該標的自身資料的模型（positive control，L-KEMB-02）。

方法（協定 2026-06-11 用戶核定）：
  - freq = 4H 主力；**dev only**（Date < 2024-12-11），最終 OOS（→2026-06-11）完全不碰。
  - 特徵（純 OHLC、unitless、跨標的可比）：vol-scaled multi-horizon returns
    （W ∈ {6,18,42,84,180,540} bars = 24h…90d）、vol ratio、range position、MA distance。
  - 標籤：未來 H=6 bars（24h）報酬方向（binary）。
  - Walk-forward 4 folds：valid = dev 末段 4 個連續等長窗；train = 起點 → valid_start − purge
    （purge = 546 bars = 最長特徵窗 540 + label horizon 6，防 rolling 洩漏）。
  - Eval（G1 同口徑）：stride=H 網格上 pos=sign(p_up−0.5)，breakeven_bps = 1e4·Σ(pos·fr)/Σ|Δpos|，
    net@maker = breakeven − 2。
  - Null（L-KEMB-02）：held-out eval 標的的 fwd return 序列做 3 個 circular shift，
    重算 net → 噪音地板分布。

執行：uv run python tools/universal_probe/loso_probe.py [--freq 4hour] [--hold-bars 6]
輸出：autoresearch/crypto_universal/reports/uni_004_g2_loso.tsv + console 摘要
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import HistGradientBoostingClassifier

# mi_lower_bound: Barber–Agakov mutual-information lower bound.
from tools.mcts_oracle.sequence_joint_probe import mi_lower_bound  # noqa: E402
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "Datas" / "universal"
OUT_DIR = REPO_ROOT / "autoresearch" / "crypto_universal" / "reports"

DEV_END = pd.Timestamp("2024-12-11")   # 最終 OOS = 2024-12-11 → 2026-06-11，本工具不碰
VALID_SPAN_START = pd.Timestamp("2021-01-01")  # 4 個 valid 窗鋪滿 2021-01 → DEV_END
N_FOLDS = 4
RET_WINDOWS = [6, 18, 42, 84, 180, 540]   # 4H bars：24h, 72h, 168h, 336h, 720h, 2160h
PURGE_BARS = max(RET_WINDOWS) + 6
MAKER_BPS = 2.0
NULL_OFFSETS = tuple(range(500, 12500, 500))  # 24 個 circular shift → pooled null 分布（單 offset 只是 1 樣本）


def load_ohlc(symbol: str, freq: str) -> pd.DataFrame:
    arr = np.load(DATA_DIR / f"{symbol}_{freq}.npy")
    idx = pd.to_datetime(arr[:, 0], unit="s")
    return pd.DataFrame(arr[:, 1:5], index=idx, columns=["Open", "High", "Low", "Close"])


def build_features(df: pd.DataFrame, hold_bars: int) -> pd.DataFrame:
    """unitless、跨標的可比特徵 + label。row = 4H bar。"""
    c = df["Close"]
    r1 = np.log(c).diff()
    sigma = r1.ewm(span=180, min_periods=60).std()  # ~30 天 EWMA 波動
    out = pd.DataFrame(index=df.index)
    for w in RET_WINDOWS:
        rw = np.log(c / c.shift(w))
        out[f"vsr_{w}"] = rw / (sigma * np.sqrt(w))
    out["vol_ratio"] = r1.rolling(18).std() / r1.rolling(180).std()
    for w in (42, 180):
        hi, lo = df["High"].rolling(w).max(), df["Low"].rolling(w).min()
        out[f"rangepos_{w}"] = ((c - lo) / (hi - lo).replace(0, np.nan) - 0.5) * 2
        ma = c.rolling(w).mean()
        out[f"madist_{w}"] = (c / ma - 1) / (sigma * np.sqrt(w))
    fwd = np.log(c.shift(-hold_bars) / c)
    out["fwd_ret"] = fwd
    out["y"] = (fwd > 0).astype(int)
    return out


def fold_valid_windows(idx: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    edges = pd.date_range(VALID_SPAN_START, DEV_END, periods=N_FOLDS + 1)
    return [(edges[i], edges[i + 1]) for i in range(N_FOLDS)]


def eval_positions(feat_va: pd.DataFrame, proba_up: np.ndarray, hold_bars: int) -> dict:
    """stride=hold_bars 網格上下注（G1 同口徑 turnover cost）。"""
    sub = np.arange(0, len(feat_va), hold_bars)
    pos = np.sign(proba_up[sub] - 0.5)
    fr = feat_va["fwd_ret"].to_numpy()[sub]
    ok = ~np.isnan(fr)
    pos, fr = pos[ok], fr[ok]
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    gross, t_sum = float((pos * fr).sum()), float(turnover.sum())
    breakeven = 1e4 * gross / t_sum if t_sum > 0 else np.nan
    return {"breakeven": breakeven, "net_maker": breakeven - MAKER_BPS,
            "gross_sum": gross, "turn_sum": t_sum, "n_bets": int(ok.sum()),
            "pos": pos, "fr": fr}


def null_band(pos: np.ndarray, fr: np.ndarray, turn_sum: float) -> tuple[list[float], list[float]]:
    """circular shift fwd returns → (null breakeven 樣本, null gross 和)。

    gross 和供呼叫端做 pooled null：per-fold null 噪音大（單 fold 數百 bets），
    正確口徑是同 offset 跨 (held,fold) 聚合後與 pooled real 比。"""
    bes, gs = [], []
    for off in NULL_OFFSETS:
        fr_s = np.roll(fr, off % len(fr))
        g = float((pos * fr_s).sum())
        gs.append(g)
        bes.append(1e4 * g / turn_sum if turn_sum > 0 else np.nan)
    return bes, gs


def fit_predict(Xtr, ytr, Xva) -> np.ndarray:
    clf = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.1, max_leaf_nodes=63,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xva)
    up_col = list(clf.classes_).index(1)
    return proba[:, up_col]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="4hour")
    ap.add_argument("--hold-bars", type=int, default=6)  # 6×4H = 24h
    args = ap.parse_args()

    feats = {}
    for s in UNIVERSE9:
        f = build_features(load_ohlc(s, args.freq), args.hold_bars)
        feats[s] = f[f.index < DEV_END]
    feat_cols = [c for c in feats["BTCUSDT"].columns if c not in ("fwd_ret", "y")]
    windows = fold_valid_windows(None)

    rows = []
    for held in UNIVERSE9:
        for k, (v0, v1) in enumerate(windows):
            tr_end = v0 - pd.Timedelta(hours=4 * PURGE_BARS)

            def stack(symbols, t0=None, t1=None):
                parts = []
                for s in symbols:
                    f = feats[s]
                    m = (f.index < tr_end) if t0 is None else ((f.index >= t0) & (f.index < t1))
                    parts.append(f[m].dropna(subset=feat_cols + ["y", "fwd_ret"]))
                return pd.concat(parts)

            va = feats[held]
            va = va[(va.index >= v0) & (va.index < v1)].dropna(subset=feat_cols + ["fwd_ret"])
            if len(va) < 200:
                continue
            Xva = va[feat_cols].to_numpy(np.float32)

            res = {}
            for mode, train_syms in [("loso", [s for s in UNIVERSE9 if s != held]),
                                     ("inuniv", UNIVERSE9)]:
                tr = stack(train_syms)
                proba_up = fit_predict(tr[feat_cols].to_numpy(np.float32),
                                       tr["y"].to_numpy(int), Xva)
                ev = eval_positions(va, proba_up, args.hold_bars)
                y_va = (va["fwd_ret"] > 0).astype(int).to_numpy()
                p2 = np.column_stack([1 - proba_up, proba_up, np.zeros_like(proba_up)])
                ev["mi_lb"] = mi_lower_bound(y_va, p2)
                res[mode] = ev
            # 規則對照（G1 同族 posCtrl）：vsr_42（≈L=168h TSMOM）符號，同一 eval grid
            rule_proba = (va["vsr_42"].to_numpy() > 0).astype(float)
            res["rule"] = eval_positions(va, rule_proba, args.hold_bars)

            nulls, null_gs = null_band(res["loso"]["pos"], res["loso"]["fr"], res["loso"]["turn_sum"])
            rows.append({
                "held_out": held, "fold": k,
                "valid": f"{str(v0)[:10]}→{str(v1)[:10]}", "n_bets": res["loso"]["n_bets"],
                "loso_breakeven": round(res["loso"]["breakeven"], 2),
                "loso_net_maker": round(res["loso"]["net_maker"], 2),
                "inuniv_breakeven": round(res["inuniv"]["breakeven"], 2),
                "inuniv_net_maker": round(res["inuniv"]["net_maker"], 2),
                "loso_mi_lb": round(res["loso"]["mi_lb"], 4),
                "inuniv_mi_lb": round(res["inuniv"]["mi_lb"], 4),
                "null_breakevens": [round(x, 2) for x in nulls[:3]],
                "null_grosses": null_gs,
                "rule_gross": res["rule"]["gross_sum"], "rule_turn": res["rule"]["turn_sum"],
                "rule_net_maker": round(res["rule"]["net_maker"], 2),
                "loso_gross": res["loso"]["gross_sum"], "loso_turn": res["loso"]["turn_sum"],
                "inuniv_gross": res["inuniv"]["gross_sum"], "inuniv_turn": res["inuniv"]["turn_sum"],
            })
            r = rows[-1]
            print(f"{held:>9s} f{k} {r['valid']}: loso net={r['loso_net_maker']:+7.2f} "
                  f"inuniv net={r['inuniv_net_maker']:+7.2f} | MI {r['loso_mi_lb']:+.4f}/"
                  f"{r['inuniv_mi_lb']:+.4f} | null={r['null_breakevens']}")

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "uni_004_g2_loso.tsv"
    df.drop(columns=["loso_gross", "loso_turn", "inuniv_gross", "inuniv_turn",
                     "null_grosses", "rule_gross", "rule_turn"]).to_csv(
        out_path, sep="\t", index=False)

    print("\n=== G2 aggregate ===")
    agg = df.groupby("held_out").agg(
        loso_net_med=("loso_net_maker", "median"),
        n_pos_folds=("loso_net_maker", lambda x: int((x > 0).sum())),
        inuniv_net_med=("inuniv_net_maker", "median"))
    print(agg.to_string())
    n_pos_sym = int((agg["loso_net_med"] > 0).sum())

    tot_loso_be = 1e4 * df["loso_gross"].sum() / df["loso_turn"].sum()
    tot_inuniv_be = 1e4 * df["inuniv_gross"].sum() / df["inuniv_turn"].sum()
    ratio = tot_loso_be / tot_inuniv_be if tot_inuniv_be > 0 else np.nan
    all_nulls = [x for r in rows for x in r["null_breakevens"]]
    print(f"\npooled breakeven: loso={tot_loso_be:+.2f} inuniv={tot_inuniv_be:+.2f} bps "
          f"→ transfer_ratio={ratio:.3f}")
    print(f"per-fold null band（參考）: min={min(all_nulls):+.2f} "
          f"med={np.median(all_nulls):+.2f} max={max(all_nulls):+.2f}")
    # pooled null：同 offset 跨 (held,fold) 聚合 → 與 pooled real 同口徑的噪音地板分布
    turn_total = df["loso_turn"].sum()
    pooled_nulls = np.array([1e4 * sum(r["null_grosses"][j] for r in rows) / turn_total
                             for j in range(len(NULL_OFFSETS))])
    pct = float((pooled_nulls < tot_loso_be).mean())
    print(f"pooled null breakeven（主裁決口徑，{len(NULL_OFFSETS)} offsets）: "
          f"min={pooled_nulls.min():+.2f} med={np.median(pooled_nulls):+.2f} "
          f"max={pooled_nulls.max():+.2f} | real {tot_loso_be:+.2f} "
          f"→ percentile={pct:.2f}")
    rule_be = 1e4 * df["rule_gross"].sum() / df["rule_turn"].sum()
    rule_pos = int((df.groupby("held_out")["rule_net_maker"].median() > 0).sum())
    print(f"rule posCtrl（vsr_42 sign，同 grid）: pooled breakeven={rule_be:+.2f} bps，"
          f"net@maker median>0 標的 {rule_pos}/9")
    print(f"\nGATE G2: held-out net@maker>0 標的數 = {n_pos_sym}/9（需 ≥5）；"
          f"transfer_ratio = {ratio:.3f}（需 ≥0.7）→ "
          f"{'PASS' if (n_pos_sym >= 5 and ratio >= 0.7) else 'FAIL'}")
    print(f"grid → {out_path}")


if __name__ == "__main__":
    main()
