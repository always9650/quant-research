"""Sequence-joint pre-check (廉價 gate) — does the windowed observation carry
information about the dp_solver optimal action?

動機與數學（與使用者議定，見 campaign 討論記錄）：
  舊 oracle-MI 用 sklearn mutual_info_classif 逐特徵、逐 bar 算「最強單因子」邊際 MI，
  測不到「整個特徵向量 + 序列」的聯合資訊——正是 NN/Transformer 能用的部分。
  本工具改用「分類器 = MI 變分下界」的正規做法：

      I(O_t ; y_t) ≥ H(y_t) − CE_val(q_θ)          (Barber–Agakov)

  其中 O_t = (x_{t-W+1}, …, x_t) 為**只用過去**的 v5 特徵序列（無洩漏），
  y_t = dp_solver 在 bar t（FLAT 起始）的最優目標倉位（標籤用未來，不進輸入）。

  q_θ 與 RL actor 同函數類（O→action 分布），但拿到最容易的訊號（dense 監督標籤、
  無 credit assignment / 探索 / 清算雜訊）。故 probe 是 RL skill 的**上界**：
    probe 贏不過 majority → RL 幾乎無望（root cause A：觀察無訊號）
    probe 贏得了         → 有訊號，前次 always-hold 是 credit-assignment 問題

三個指標（valid split；test 保留不動）：
  ① MI 下界  Î_LB = H(ŷ) − CE_val             （nats；>0 才有聯合資訊）
  ② 預測技巧 balanced-acc / macro-F1 / OvR-AUC vs majority（含 stride=D 重疊校正 p 值）
  ③ 經濟天花板：把 ŷ 餵回 dp_solver 損益帳 → OOS Sharpe（leverage-invariant）+ trades

兩階段 probe（使用者議定）：GBDT 粗篩（per-bar 聯合）→ tiny-Transformer（序列）。

執行：
  uv run --active python tools/mcts_oracle/sequence_joint_probe.py \
      --v5-npy Datas/BTCUSDT_1min_v5.npy --window 60 --ds 30 60 120 180 240 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# repo root 上 sys.path，使直接以 script 執行時 tools.* / modules.* 可 import
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score

from tools.mcts_oracle.dp_solver import solve_dp, FLAT

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_v5_bigwindow" / "reports"

TRAIN_END = pd.Timestamp("2022-01-01")   # dev/test 邊界（資料契約）
SPLIT_RATE = 0.70                         # dev 內 train/valid
BARS_PER_YEAR_1MIN = 365.25 * 24 * 60     # 1min annualization
NON_FEAT = {"Date", "Open", "High", "Low", "Close", "Volume"}


# ───────────────────────── data ─────────────────────────

def load_v5(npy_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """回傳 (close, dt, X, feat_names)。X 為 float32 特徵矩陣（不含 OHLC/Date）。"""
    txt = npy_path.with_suffix(".txt")
    cols = txt.read_text().split()
    arr = np.load(npy_path, allow_pickle=True).astype(np.float64)
    assert arr.shape[1] == len(cols), f"npy cols {arr.shape[1]} != txt {len(cols)}"
    col_idx = {c: i for i, c in enumerate(cols)}
    dt = pd.to_datetime(arr[:, col_idx["Date"]], unit="s").values
    close = arr[:, col_idx["Close"]].astype(np.float64)
    feat_names = [c for c in cols if c not in NON_FEAT]
    X = np.column_stack([arr[:, col_idx[c]] for c in feat_names]).astype(np.float32)
    return close, dt, X, feat_names


def split_indices(dt: np.ndarray) -> dict[str, np.ndarray]:
    """time-ordered split：dev=<TRAIN_END（內 70/30），test=>=TRAIN_END。"""
    dev = np.where(dt < np.datetime64(TRAIN_END))[0]
    test = np.where(dt >= np.datetime64(TRAIN_END))[0]
    cut = int(len(dev) * SPLIT_RATE)
    return {"train": dev[:cut], "valid": dev[cut:], "test": test}


# ─────────────────────── labels (dp_solver) ───────────────────────

def labels_for_split(close: np.ndarray, idx: np.ndarray, D: int,
                     cost: float, leverage: float, pratio: float) -> np.ndarray:
    """在單一 split 連續區段內跑 dp_solver，回傳 best_target（FLAT 起始）。

    尾端 D bars 無足夠 lookahead → -1（後續過濾）。per-split 確保標籤不跨界偷看。
    """
    sub_close = close[idx]
    out = solve_dp(sub_close, lookahead_D=D, cost_per_side=cost,
                   leverage=leverage, position_ratio=pratio)
    return out["best_target"][:, FLAT].astype(np.int64)


# ─────────────────────── metrics ───────────────────────

def entropy_nats(y: np.ndarray) -> float:
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log(p)).sum())


def mi_lower_bound(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Barber–Agakov：Î_LB = H(y) − CE。proba 為 (N,3) 類別機率。"""
    ce = log_loss(y_true, proba, labels=[0, 1, 2])
    return entropy_nats(y_true) - ce


def overlap_corrected_pvalue(y_true: np.ndarray, y_pred: np.ndarray, D: int) -> dict:
    """stride=D 次抽樣（降相鄰標籤重疊）後，accuracy 是否顯著 > majority。"""
    sub_t, sub_p = y_true[::D], y_pred[::D]
    if len(sub_t) < 30:
        return {"n_sub": len(sub_t), "acc_sub": float("nan"),
                "maj_sub": float("nan"), "pvalue": float("nan")}
    maj_class = np.bincount(sub_t, minlength=3).argmax()
    maj = float((sub_t == maj_class).mean())
    hits = int((sub_t == sub_p).sum())
    # 單尾 binomial：H0 命中率 = majority baseline
    p_null = max(maj, 1e-9)
    res = binomtest(hits, len(sub_t), p_null, alternative="greater")
    return {"n_sub": int(len(sub_t)), "acc_sub": float(hits / len(sub_t)),
            "maj_sub": maj, "pvalue": float(res.pvalue)}


def skill_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray,
                  D: int) -> dict:
    maj_class = np.bincount(y_true, minlength=3).argmax()
    maj_acc = float((y_true == maj_class).mean())
    out = {
        "acc": float((y_true == y_pred).mean()),
        "majority_acc": maj_acc,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2],
                                   average="macro", zero_division=0)),
    }
    try:
        present = np.unique(y_true)
        if len(present) == 3:
            out["ovr_auc"] = float(roc_auc_score(
                y_true, proba, multi_class="ovr", labels=[0, 1, 2]))
        else:
            out["ovr_auc"] = float("nan")
    except Exception:
        out["ovr_auc"] = float("nan")
    out.update({f"sig_{k}": v for k, v in
                overlap_corrected_pvalue(y_true, y_pred, D).items()})
    return out


# legs(curr,target) cost table — 與 dp_solver 一致
_LEGS = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.float64)
_POS_SIGN = np.array([-1.0, 0.0, 1.0])


def economic_ceiling(actions: np.ndarray, close: np.ndarray, idx: np.ndarray,
                     cost: float, leverage: float, pratio: float) -> dict:
    """跟隨 probe 預測動作的 per-bar 損益 → OOS Sharpe（leverage 不變）+ trades。

    Sharpe 對 leverage/position_ratio 不變（曝險同乘分子分母）；故為純訊號天花板。
    另報 leverage=1 的複利 CAGR（無清算模型）作參考。
    """
    sub_close = close[idx]
    r = np.zeros(len(sub_close))
    r[:-1] = np.diff(sub_close) / sub_close[:-1]
    pos = _POS_SIGN[actions]
    prev = np.concatenate([[1], actions[:-1]])  # 起始 FLAT(=1)
    legs = _LEGS[prev, actions]
    exposure = leverage * pratio
    gross = pos * exposure * r
    fees = cost * exposure * legs
    net = gross - fees
    valid = actions >= 0
    net, gross = net[valid], gross[valid]
    ann = np.sqrt(BARS_PER_YEAR_1MIN)
    def _sharpe(x):
        s = x.std()
        return float(x.mean() / s * ann) if s > 1e-12 else 0.0
    # leverage=1 複利 CAGR（純參考）
    net1 = (pos[valid] * 1.0 * pratio * r[valid]
            - cost * 1.0 * pratio * legs[valid])
    eq = np.cumprod(1.0 + net1)
    years = valid.sum() / BARS_PER_YEAR_1MIN
    cagr = float(eq[-1] ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else -1.0
    n_trades = int((legs[valid] > 0).sum())
    return {"sharpe_net": _sharpe(net), "sharpe_gross": _sharpe(gross),
            "cagr_lev1": cagr, "n_trades": n_trades,
            "trade_rate": float(n_trades / max(valid.sum(), 1))}


# ─────────────────────── GBDT stage ───────────────────────

def run_gbdt(Xtr, ytr, Xva, yva, D, close, va_idx, args) -> dict:
    valid_tr = ytr >= 0
    clf = HistGradientBoostingClassifier(
        max_iter=args.gbdt_iter, learning_rate=0.1, max_depth=None,
        max_leaf_nodes=63, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=0)
    clf.fit(Xtr[valid_tr], ytr[valid_tr])
    vmask = yva >= 0
    proba = clf.predict_proba(Xva[vmask])
    # 對齊 3 類欄位（clf.classes_ 可能缺類）
    full = np.zeros((proba.shape[0], 3))
    for j, c in enumerate(clf.classes_):
        full[:, c] = proba[:, j]
    pred = full.argmax(1)
    yt = yva[vmask]
    m = {"probe": "gbdt", "D": D}
    m["mi_lb"] = mi_lower_bound(yt, full)
    m.update(skill_metrics(yt, pred, full, D))
    # economic：把預測動作放回 valid split 全長（無預測處設 FLAT）
    acts = np.full(len(va_idx), FLAT, dtype=np.int64)
    acts[np.where(vmask)[0]] = pred
    m.update(economic_ceiling(acts, close, va_idx, args.cost, args.leverage, args.pratio))
    return m


# ─────────────────────── tiny-Transformer stage ───────────────────────

def run_transformer(close, X, tr_idx, va_idx, ytr, yva, D, args) -> dict:
    import torch
    import torch.nn as nn

    dev = torch.device("mps" if torch.backends.mps.is_available()
                       else "cuda" if torch.cuda.is_available() else "cpu")
    W, F = args.window, X.shape[1]

    def make_windows(split_idx, y, n_cap, rng):
        """合法視窗中心：相對 split 內位置 p∈[W-1, len-1] 且 y[p]>=0。
        視窗取 split 內 [p-W+1, p]（純過去、不跨 split）。"""
        L = len(split_idx)
        cand = np.where(y >= 0)[0]
        cand = cand[cand >= W - 1]
        if len(cand) > n_cap:
            cand = rng.choice(cand, n_cap, replace=False)
        cand.sort()
        return cand

    rng = np.random.default_rng(0)
    tr_pos = make_windows(tr_idx, ytr, args.tf_train_cap, rng)
    va_pos = make_windows(va_idx, yva, args.tf_valid_cap, rng)

    Xtr_split = np.ascontiguousarray(X[tr_idx])   # (Ltr, F)
    Xva_split = np.ascontiguousarray(X[va_idx])
    # stride view：window 結束於 p（含）→ swv[p-W+1] = Xsplit[p-W+1:p+1].T，無複製
    swv_tr = np.lib.stride_tricks.sliding_window_view(Xtr_split, W, axis=0)  # (L-W+1, F, W)
    swv_va = np.lib.stride_tricks.sliding_window_view(Xva_split, W, axis=0)

    def gather(swv, centers):  # centers=p → (b, W, F) float32
        w = swv[centers - (W - 1)]             # (b, F, W)
        return np.ascontiguousarray(w.transpose(0, 2, 1), dtype=np.float32)

    def batch_windows(swv, centers, bs):
        for i in range(0, len(centers), bs):
            c = centers[i:i + bs]
            yield torch.from_numpy(gather(swv, c)), c

    class TinyTF(nn.Module):
        def __init__(self, F, d=args.tf_dmodel, nhead=4, layers=args.tf_layers):
            super().__init__()
            self.emb = nn.Linear(F, d)
            self.pos = nn.Parameter(torch.zeros(1, W, d))
            enc = nn.TransformerEncoderLayer(d, nhead, d * 2, dropout=0.1,
                                             batch_first=True, activation="gelu")
            self.tf = nn.TransformerEncoder(enc, layers)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))

        def forward(self, x):
            h = self.emb(x) + self.pos
            h = self.tf(h)
            return self.head(h[:, -1])   # last-token

    model = TinyTF(F).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.tf_lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    ytr_t = torch.from_numpy(ytr[tr_pos]).long()
    bs = args.tf_batch

    best_ce, best_state, patience = 1e9, None, 0
    for ep in range(args.tf_epochs):
        model.train()
        perm = rng.permutation(len(tr_pos))
        tot = 0.0
        for j in range(0, len(tr_pos), bs):
            sel = perm[j:j + bs]
            c = tr_pos[sel]
            xb = torch.from_numpy(gather(swv_tr, c)).to(dev)
            yb = ytr_t[sel].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(sel)
        # valid CE
        model.eval()
        probas, ys = [], []
        with torch.no_grad():
            for xb, c in batch_windows(swv_va, va_pos, bs):
                p = torch.softmax(model(xb.to(dev)), -1).cpu().numpy()
                probas.append(p); ys.append(yva[c])
        proba = np.concatenate(probas); yt = np.concatenate(ys)
        ce = log_loss(yt, proba, labels=[0, 1, 2])
        print(f"    [TF D={D}] epoch {ep} train_ce={tot/len(tr_pos):.4f} valid_ce={ce:.4f}")
        if ce < best_ce - 1e-4:
            best_ce, best_state, patience = ce, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= args.tf_patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    probas, ys, centers = [], [], []
    with torch.no_grad():
        for xb, c in batch_windows(swv_va, va_pos, bs):
            p = torch.softmax(model(xb.to(dev)), -1).cpu().numpy()
            probas.append(p); ys.append(yva[c]); centers.append(c)
    proba = np.concatenate(probas); yt = np.concatenate(ys)
    cc = np.concatenate(centers)
    pred = proba.argmax(1)

    m = {"probe": "tinyTF", "D": D}
    m["mi_lb"] = mi_lower_bound(yt, proba)
    m.update(skill_metrics(yt, pred, proba, D))
    acts = np.full(len(va_idx), FLAT, dtype=np.int64)
    acts[cc] = pred
    m.update(economic_ceiling(acts, close, va_idx, args.cost, args.leverage, args.pratio))
    return m


# ─────────────────────── orchestration ───────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5-npy", default="Datas/BTCUSDT_1min_v5.npy")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--ds", type=int, nargs="+", default=[30, 60, 120, 180, 240, 300])
    ap.add_argument("--cost", type=float, default=0.0007)
    ap.add_argument("--leverage", type=float, default=50.0)
    ap.add_argument("--pratio", type=float, default=0.85)
    ap.add_argument("--gbdt-iter", type=int, default=300)
    ap.add_argument("--skip-tf", action="store_true", help="只跑 GBDT 粗篩")
    ap.add_argument("--skip-gbdt", action="store_true", help="跳過 GBDT，只跑 tinyTF")
    ap.add_argument("--tf-train-cap", type=int, default=300_000)
    ap.add_argument("--tf-valid-cap", type=int, default=120_000)
    ap.add_argument("--tf-dmodel", type=int, default=64)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-epochs", type=int, default=12)
    ap.add_argument("--tf-patience", type=int, default=3)
    ap.add_argument("--tf-batch", type=int, default=512)
    ap.add_argument("--tf-lr", type=float, default=3e-4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npy = REPO_ROOT / args.v5_npy
    print(f"loading {npy} ...")
    close, dt, X, feat_names = load_v5(npy)
    sp = split_indices(dt)
    print(f"bars: total={len(close):,} train={len(sp['train']):,} "
          f"valid={len(sp['valid']):,} test={len(sp['test']):,} (test untouched)")
    print(f"features: {len(feat_names)} | window={args.window} | Ds={args.ds}")

    rows = []
    for D in args.ds:
        print(f"\n========== D={D} ==========")
        ytr = labels_for_split(close, sp["train"], D, args.cost, args.leverage, args.pratio)
        yva = labels_for_split(close, sp["valid"], D, args.cost, args.leverage, args.pratio)
        dist = np.bincount(yva[yva >= 0], minlength=3)
        print(f"  valid label dist SHORT/FLAT/LONG = {dist.tolist()}  H(y)={entropy_nats(yva[yva>=0]):.4f} nats")

        if not args.skip_gbdt:
            gm = run_gbdt(X[sp["train"]], ytr, X[sp["valid"]], yva, D, close, sp["valid"], args)
            print(f"  [GBDT] MI_LB={gm['mi_lb']:.4f} bal_acc={gm['balanced_acc']:.4f} "
                  f"macro_f1={gm['macro_f1']:.4f} sharpe_net={gm['sharpe_net']:.3f} "
                  f"trades={gm['n_trades']} sig_p={gm['sig_pvalue']:.3g}")
            rows.append(gm)

        if not args.skip_tf:
            tm = run_transformer(close, X, sp["train"], sp["valid"], ytr, yva, D, args)
            print(f"  [tinyTF] MI_LB={tm['mi_lb']:.4f} bal_acc={tm['balanced_acc']:.4f} "
                  f"macro_f1={tm['macro_f1']:.4f} sharpe_net={tm['sharpe_net']:.3f} "
                  f"trades={tm['n_trades']} sig_p={tm['sig_pvalue']:.3g}")
            rows.append(tm)

    df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "seq_joint_probe_results.tsv"
    # skip-gbdt 時把先前已存的 GBDT rows 併回，避免覆蓋
    if args.skip_gbdt and out_tsv.exists():
        prev = pd.read_csv(out_tsv, sep="\t")
        prev = prev[prev["probe"] != "tinyTF"]  # 去舊 tinyTF，保留 GBDT
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_tsv}")
    print("\n================ SUMMARY (valid split) ================")
    show = ["probe", "D", "mi_lb", "balanced_acc", "majority_acc", "macro_f1",
            "ovr_auc", "sharpe_net", "n_trades", "sig_pvalue"]
    print(df[show].to_string(index=False))
    print("\nGate 綠燈線：sharpe_net>0 且 sig_pvalue<0.05（勝 majority 顯著）→ 進 V*-shaping RL")


if __name__ == "__main__":
    main()
