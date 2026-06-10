"""Kronos embedding 增量 MI probe（路徑 B）— btcusdt_1min_kronos_embed Phase 1/2。

問題：Kronos hidden embedding 是否帶有「forecast 純量（路徑 A）證明沒有」的增量非線性 MI，
且增量於現有 v5 + CS baseline？

沿用 cross_sectional_probe 的 build_btc_v5 / build_cs_features + solve_dp 最優方向 target
+ mi_lower_bound（Barber-Agakov 下界）+ walk-forward。比較：
  baseline  = v5 + CS（現有全部手工特徵）
  augmented = v5 + CS + Kronos embedding

**stride-safe**：embedding 在 strided anchor 上抽取，故 economic 指標自寫 per-anchor horizon-D
forward-return + round-trip cost（不用 economic_ceiling 的 consecutive-diff，後者假設 va_idx 連續）。
主 gate 信號 = MI_LB 增量（承接 L-KRONOS-10：路徑 A IC 強但 MI 負 = 線性排名器無非線性 edge）。

embedding 降維：per-fold 在 train 上 fit PCA（避免洩漏），baseline+augmented 同套 base 特徵。

用法：
  uv run python tools/kronos_embed/kronos_embed_probe.py \
    --emb-npy Datas/BTCUSDT_1min_kembed.npy --ds 60 240 --folds 4 --pca 64
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

import tools.mcts_oracle.sequence_joint_probe as sjp
from tools.mcts_oracle.sequence_joint_probe import mi_lower_bound, skill_metrics
from tools.mcts_oracle.sequence_joint_probe_wf import walk_forward_blocks
from tools.mcts_oracle.cross_sectional_probe import build_btc_v5, build_cs_features, UNIVERSE
from tools.mcts_oracle.dp_solver import solve_dp, FLAT

_POS_SIGN = np.array([-1.0, 0.0, 1.0])  # action 0=short,1=flat,2=long（與 dp_solver 一致）


def load_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray]:
    emb = np.load(path).astype(np.float32)                                  # (N, d_model)
    ts = np.load(str(path).replace(".npy", "_ts.npy")).astype(np.int64)     # (N,) unix 秒
    return ts, emb


def fit_gbdt(Xtr, ytr, Xva, yva, gbdt_iter):
    clf = HistGradientBoostingClassifier(
        max_iter=gbdt_iter, learning_rate=0.1, max_leaf_nodes=63,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    vt = ytr >= 0
    clf.fit(Xtr[vt], ytr[vt])
    vmask = yva >= 0
    proba = clf.predict_proba(Xva[vmask])
    full = np.zeros((proba.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = proba[:, j]
    return full, vmask


def net_edge_bps(pred, y_idx, close, D, cost):
    """per-anchor horizon-D forward log-return，依預測方向下注，扣 round-trip cost（2 legs）。
    回傳每筆下注的平均淨 edge（bps）。stride-safe（不依賴 anchor 連續）。"""
    ok = y_idx + D < len(close)
    fr = np.zeros(len(y_idx))
    fr[ok] = np.log(close[y_idx[ok] + D] / close[y_idx[ok]])
    sign = _POS_SIGN[pred]
    traded = pred != FLAT
    net = sign * fr - traded * 2.0 * cost  # 2 legs round-trip
    n_tr = max(int(traded.sum()), 1)
    return float(net[traded].mean() * 1e4) if traded.any() else 0.0, int(traded.sum())


def run_arm(label, Xb_base, Xemb, A, close, dates_unix, args):
    """Xb_base = v5+CS（baseline）；Xemb = embedding（augmented 加這塊，可 PCA）。"""
    rows = []
    for D in args.ds:
        yf = solve_dp(close, D, args.cost, args.leverage, args.pratio)["best_target"][:, FLAT].astype(np.int64)
        yA = yf[A]
        folds = walk_forward_blocks(len(A), args.folds)
        acc = {"baseline": [], "augmented": []}
        for tr, va in folds:
            ytr, yva = yA[tr], yA[va]
            if (yva >= 0).sum() < 200 or (ytr >= 0).sum() < 1000:
                continue
            # PCA on embedding（fit train only）
            if args.pca > 0 and Xemb.shape[1] > args.pca:
                pca = PCA(n_components=args.pca, random_state=0)
                emb_tr = pca.fit_transform(Xemb[tr]); emb_va = pca.transform(Xemb[va])
            else:
                emb_tr, emb_va = Xemb[tr], Xemb[va]
            Xtr_b, Xva_b = Xb_base[tr], Xb_base[va]
            Xtr_a = np.concatenate([Xtr_b, emb_tr], axis=1)
            Xva_a = np.concatenate([Xva_b, emb_va], axis=1)
            for mode, (Xt, Xv) in (("baseline", (Xtr_b, Xva_b)), ("augmented", (Xtr_a, Xva_a))):
                full, vmask = fit_gbdt(Xt, ytr, Xv, yva, args.gbdt_iter)
                yt = yva[vmask]; pred = full.argmax(1)
                edge, n_tr = net_edge_bps(pred, A[va][vmask], close, D, args.cost)
                acc[mode].append({"mi_lb": mi_lower_bound(yt, full),
                                  "bal_acc": skill_metrics(yt, pred, full, D)["balanced_acc"],
                                  "net_edge_bps": edge, "n_trades": n_tr})
        if not acc["baseline"]:
            continue
        agg = {m: {k: float(np.median([r[k] for r in acc[m]]))
                   for k in ("mi_lb", "bal_acc", "net_edge_bps", "n_trades")}
               for m in ("baseline", "augmented")}
        r = {"arm": label, "D": D, "n_folds": len(acc["baseline"])}
        for k in ("mi_lb", "bal_acc", "net_edge_bps", "n_trades"):
            r[f"{k}_base"] = agg["baseline"][k]; r[f"{k}_aug"] = agg["augmented"][k]
            r[f"{k}_delta"] = agg["augmented"][k] - agg["baseline"][k]
        rows.append(r)
        print(f"\n  [{label} D={D}] median across {r['n_folds']} folds:")
        print(f"    baseline  MI_LB={r['mi_lb_base']:+.4f} bal_acc={r['bal_acc_base']:.4f} "
              f"net_edge={r['net_edge_bps_base']:+.2f}bps")
        print(f"    augmented MI_LB={r['mi_lb_aug']:+.4f} bal_acc={r['bal_acc_aug']:.4f} "
              f"net_edge={r['net_edge_bps_aug']:+.2f}bps")
        print(f"    Δ(aug-base) MI_LB={r['mi_lb_delta']:+.4f} bal_acc={r['bal_acc_delta']:+.4f} "
              f"net_edge={r['net_edge_bps_delta']:+.2f}bps")
        pf = [a["mi_lb"] - b["mi_lb"] for a, b in zip(acc["augmented"], acc["baseline"])]
        print(f"    per-fold ΔMI_LB: {['%+.4f' % v for v in pf]}")
    return rows


def build_cs_embed(emb_btc: np.ndarray, ts_btc: np.ndarray, alt_symbols: list[str],
                   emb_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Cross-sectional embedding 特徵（在 BTC anchor 時間戳上）。

    對齊 CS_RelStr 的精神，但在 embedding 空間：
      rel    = emb_BTC − basket_mean(alts)   （BTC 相對籃子的表徵偏移）
      basket = mean(all 5)                    （共同因子表徵）
    只保留 5 標的 embedding 全齊的 anchor。回傳 (keep_ts, X_csemb (n, 2*d_model))。
    """
    mats = {"BTCUSDT": pd.DataFrame(emb_btc, index=ts_btc)}
    for s in alt_symbols:
        e = np.load(emb_dir / f"{s}_1min_kembed.npy").astype(np.float32)
        t = np.load(emb_dir / f"{s}_1min_kembed_ts.npy").astype(np.int64)
        mats[s] = pd.DataFrame(e, index=t)
    common = mats["BTCUSDT"].index
    for s in alt_symbols:
        common = common.intersection(mats[s].index)
    common = common.sort_values()
    stack = np.stack([mats[s].loc[common].to_numpy(np.float32) for s in mats], axis=0)  # (5, n, d)
    basket = stack.mean(axis=0)
    alt_mean = stack[1:].mean(axis=0)
    rel = stack[0] - alt_mean
    return common.to_numpy(np.int64), np.concatenate([rel, basket], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-npy", default="Datas/BTCUSDT_1min_kembed.npy")
    ap.add_argument("--cs-emb", action="store_true",
                    help="cross-sectional 臂：emb 特徵改為 rel(BTC−alts)+basket（5 標的全齊 anchor）")
    ap.add_argument("--alt-symbols", nargs="+", default=["ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"])
    ap.add_argument("--ds", type=int, nargs="+", default=[60, 240])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=250)
    ap.add_argument("--pca", type=int, default=64, help="embedding PCA 維度（0=raw 832，per-fold fit train）")
    ap.add_argument("--no-cs", action="store_true", help="baseline 僅 v5（排除 CS，純單標的對照）")
    ap.add_argument("--shuffle-null", action="store_true", help="加跑 embedding circular-roll null 對照")
    ap.add_argument("--null-offsets", type=int, default=3, help="shuffle-null 的 roll offset 數（估噪音地板分布）")
    ap.add_argument("--positive-control", action="store_true",
                    help="加跑 v5-only vs v5+CS（已知真訊號）驗證 probe 在此 n 下有偵測力")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "autoresearch" / "btcusdt_1min_kronos_embed" / "reports"))
    args = ap.parse_args()
    sjp.BARS_PER_YEAR_1MIN = 365.25 * 24 * 60
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("building BTC v5 + CS ...")
    dates, close, Xb, featb = build_btc_v5()
    Xcs, featcs = build_cs_features(dates, UNIVERSE, live_mask=True)
    dates_unix = pd.DatetimeIndex(dates).asi8 // 10**9
    Xbase = Xb if args.no_cs else np.concatenate([Xb, Xcs], axis=1)
    print(f"  v5 feat={len(featb)}  CS feat={len(featcs)}  baseline dims={Xbase.shape[1]}  bars={len(close):,}")

    # align embeddings → v5 grid by timestamp
    emb_ts, emb = load_embeddings(REPO_ROOT / args.emb_npy)
    pos = pd.Series(np.arange(len(dates_unix)), index=dates_unix)
    matched = pos.reindex(emb_ts)
    keep = matched.notna().to_numpy()
    A = matched[keep].to_numpy().astype(np.int64)
    emb = emb[keep]
    order = np.argsort(A); A = A[order]; emb = emb[order]
    print(f"  embeddings={len(emb_ts):,} matched-to-grid={len(A):,}  d_model={emb.shape[1]}  pca={args.pca}")

    if args.cs_emb:
        # cross-sectional 臂：emb 換成 rel+basket，anchor 縮至 5 標的交集
        keep_ts, emb_cs = build_cs_embed(emb, np.asarray(dates_unix)[A], args.alt_symbols,
                                         REPO_ROOT / "Datas")
        sel = pd.Series(np.arange(len(A)), index=np.asarray(dates_unix)[A]).loc[keep_ts].to_numpy()
        A = A[sel]; emb = emb_cs
        print(f"  cross-sectional anchors（5 標的全齊）={len(A):,}  csemb dims={emb.shape[1]}")

    Xbase_A = Xbase[A]
    lbl = ("crossSec" if args.cs_emb else "single") + ("" if args.no_cs else "+CS")
    rows = run_arm(lbl, Xbase_A, emb, A, close, dates_unix, args)
    # shuffle-null：circular-roll embedding 列破壞與標籤時間對齊（保留 emb 邊際分布）。
    # 若 null Δ ≈ real Δ → 正號增量是 GBDT 多吃自由度 artifact，非真訊號。
    # 多 offset：單一 roll 只是 null 分布的一個樣本，噪音地板須以多 offset 估計。
    if args.shuffle_null:
        n_off = max(args.null_offsets, 1)
        for j in range(n_off):
            off = (j + 1) * len(emb) // (n_off + 1)
            emb_sh = np.ascontiguousarray(np.roll(emb, off, axis=0))
            rows += run_arm(f"{lbl}-shufNull{j+1}", Xbase_A, emb_sh, A, close, dates_unix, args)
    # positive control：v5-only vs v5+CS（CS 是 cross_asset campaign 已證實的真訊號）。
    # 若本 probe 設定（n、fold、GBDT）連已知真訊號都偵測不到（Δ ≯ 其 null），
    # 代表 probe underpowered，embedding 的 NoGo 只是「測不到」而非「不存在」。
    if args.positive_control:
        Xcs_A = Xcs[A].astype(np.float32)
        rows += run_arm("posCtrl-CS", Xb[A], Xcs_A, A, close, dates_unix, args)
        off = len(Xcs_A) // 2
        cs_sh = np.ascontiguousarray(np.roll(Xcs_A, off, axis=0))
        rows += run_arm("posCtrl-CS-shufNull", Xb[A], cs_sh, A, close, dates_unix, args)

    df = pd.DataFrame(rows)
    out = out_dir / ("kronos_embed_cs_results.tsv" if args.cs_emb else "kronos_embed_results.tsv")
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out}")
    print("\n判定（主信號 MI_LB 增量）：")
    print("  MI_LB_delta > 0 且超 fold noise → embedding 帶 forecast 純量沒有的增量非線性 MI（背書路徑 B）")
    print("  MI_LB_delta ≤ 0 → 與路徑 A 一致，embedding 無增量（單標的臂 NoGo，賭注移交 cross-sectional）")


if __name__ == "__main__":
    main()
