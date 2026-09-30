#!/usr/bin/env python
"""well_bcretest1 P1 — raw-vs-feature 可分性三臂（6b 好 / 壞觸發；BTC F1–F4）。

spec：autoresearch/well_bcretest1/design.md §P1（預註冊 217d77a）。
座標與儀器逐字沿 Stage 6b Part C（s6b_g2_mi_probe.part_c）：同一批觸發、同折、
同 GBDT_KW seed 0、label-shuffled 20 抽 p95、可分 ⇔ AUC > p95 於 ≥ 3/4 折。

輸入臂：
  FEAT      v5 進場格特徵 + v（Part C 逐字；P0 = 與凍結 TSV 逐格對帳）
  RAW{L}    進場 bar 往前 L ∈ {60,240} 根 1-min raw：5 通道 × L（方向對齊）+ v → GBDT
  CNN{L}    同張量 → 小 1D-conv（seed 0、CPU）
  COMB{L}   FEAT ⊕ RAW{L}
  VOL       ATR15/C15（最後已收盤 15-min bar）+ v（vol 捷徑基線）；另報 ATR 單變數秩 AUC
  RAWSUM    raw 視窗手工摘要（報告層）

輸出：autoresearch/well_bcretest1/reports/wbr1_p1_cells.tsv（每 arm×fold×input 一列）

執行（repo root）：
  uv run python tools/well_gen/wbr1_p1_sep.py [--smoke] [--inputs FEAT RAW60 ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from tools.mcts_oracle.s5_g2_mi_probe import (  # noqa: E402
    GBDT_KW, NULL_OFFSETS, load_cache, ovr_auc)
from tools.mcts_oracle.s6b_g2_mi_probe import (  # noqa: E402
    FOLDS, REPORTS as S6B_REPORTS, load_slices, trig_samples)
from tools.mcts_oracle.s6_ta_scanner import tf_resample, wilder_atr  # noqa: E402

OUT_DIR = REPO_ROOT / "autoresearch" / "well_bcretest1" / "reports"
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_OHLCV.npy"
ARMS = [f"s6b_{src}_{ex}_{dw}_n3_c40"
        for src in ("donch", "zz", "engulf")
        for ex in ("he", "mfe")
        for dw in ("d1W60", "d15W300")]
WINDOWS = (60, 240)
SIGMA_WIN = 240
VOL_WIN = 240
# 本井座標是 BTC 1-min dev（design.md §P1「BTC dev < 2022-01-01」；F1–F4 的 valid_end_excl
# 最遠到 2022-01-01，見 wf_folds.json）。RAW_NPY 的尾端長度隨快取版本變動，故在載入時切齊：
# 切齊後任何 dev 內索引的讀數都與尾端版本無關，也不可能在 2022+ frozen test 上取到任何一根 bar。
DEV_END = pd.Timestamp("2022-01-01 00:00:00")
INPUTS_ALL = ("FEAT", "VOL", "RAWSUM", "RAW60", "RAW240", "COMB60", "COMB240",
              "CNN60", "CNN240")
# 補充臂（post-hoc 儀器補正，報告層標記 supp）：σ 標準化把絕對 vol 水位（唯一已知預測量）
# 從 raw 視窗拿掉了；*V 變體把 log σ₂₄₀ 與 ATR15/C15 兩個標量加回輸入（raw 資訊集 ⊇ 價格）。
INPUTS_SUPP = ("RAWSUMV", "RAWV60", "RAWV240", "CNNV60", "CNNV240")


def parse_arm(arm: str) -> dict:
    _, src, ex, dw, n, c = arm.split("_")
    return dict(arm=arm, src=src, exit=ex, dw=dw, delta=1 if dw == "d1W60" else 15,
                col=f"{src}_{ex}_{n}_{c}")


# ── raw 1-min 通道 ──────────────────────────────────────────────────────────

class RawBook:
    """1-min raw OHLCV 逐列通道 + 因果標準化量 + ATR15（15-min TF、Wilder 20）。

    載入時切到 DEV_END（保留 ts < DEV_END 的列）。所有通道都是因果的（trailing std／
    rolling mean／Wilder ATR、視窗一律往前取），切掉尾端不會動到任何留下來的列，
    故已結案讀數不變；來源快取沒覆蓋到 dev 末端時 raise，而不是安靜地少算。
    """

    def __init__(self):
        arr = np.load(RAW_NPY, allow_pickle=True)
        ts = pd.DatetimeIndex(arr[:, 0]).values.astype("datetime64[ns]").astype(np.int64)
        dev = ts < DEV_END.value
        if not dev.any():
            raise ValueError(f"{RAW_NPY.name} 沒有 {DEV_END} 之前的 1-min bar，本井無資料可跑。")
        last = pd.Timestamp(ts[dev].max())
        if last < DEV_END - pd.Timedelta(days=1):
            raise ValueError(
                f"{RAW_NPY.name} 的 dev 段只到 {last}，未覆蓋 dev 末端 {DEV_END}；"
                "快取可能被換成截斷版，請確認讀的是哪一個檔案再重跑。")
        arr = arr[dev]
        self.ts = ts[dev]
        o, h, l, c = (arr[:, i].astype(np.float64) for i in range(1, 5))
        v = arr[:, 5].astype(np.float64)
        lc = np.log(c)
        r = np.zeros(len(c))
        r[1:] = np.diff(lc)
        self.ret = r
        self.up = np.log(h) - np.log(np.maximum(o, c))
        self.lo = np.log(np.minimum(o, c)) - np.log(l)
        self.body = lc - np.log(o)
        self.logv = np.log1p(v)
        s = pd.Series(r)
        self.sigma = s.rolling(SIGMA_WIN, min_periods=SIGMA_WIN).std().to_numpy()
        self.vbar = pd.Series(np.log1p(v)).rolling(VOL_WIN, min_periods=VOL_WIN).mean().to_numpy()
        self.gap = np.zeros(len(c), dtype=bool)
        self.gap[1:] = np.diff(self.ts) > 60 * 10 ** 9
        # ATR15：calendar-floor 15-min bins；cidx = 每 15-min bar 最後 1-min 列
        ts64 = self.ts.astype("datetime64[ns]")
        O, H, L, C, cidx = tf_resample(ts64, o, h, l, c, 15)
        self.atr15_rel = wilder_atr(H, L, C) / C
        self.cidx15 = cidx

    def locate(self, ts_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.searchsorted(self.ts, ts_ns)
        idx = np.clip(idx, 0, len(self.ts) - 1)
        ok = self.ts[idx] == ts_ns
        assert ok.mean() > 0.999, f"raw join {ok.mean():.4f}"
        return idx, ok

    def window(self, idx: np.ndarray, v: np.ndarray, L: int) -> np.ndarray:
        """(N, 5, L) 方向對齊、σ 標準化通道；視窗 = [idx−L+1, idx]。"""
        offs = np.arange(-L + 1, 1)
        ii = idx[:, None] + offs[None, :]
        ii = np.clip(ii, 0, len(self.ts) - 1)
        sig = self.sigma[idx][:, None]
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nan)
        vv = v[:, None]
        ret = self.ret[ii] / sig * vv
        body = self.body[ii] / sig * vv
        up, lo = self.up[ii] / sig, self.lo[ii] / sig
        up_a = np.where(vv > 0, up, lo)          # v=−1 時上下影對調
        lo_a = np.where(vv > 0, lo, up)
        logv = self.logv[ii] - self.vbar[idx][:, None]
        X = np.stack([ret, body, up_a, lo_a, logv], axis=1).astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def n_gap(self, idx: np.ndarray, L: int) -> int:
        cs = np.cumsum(self.gap)
        lo = np.clip(idx - L + 1, 0, None)
        return int(((cs[idx] - cs[lo]) > 0).sum())

    def level(self, idx: np.ndarray) -> np.ndarray:
        """(N,2) 絕對 vol 水位：log σ₂₄₀、ATR15/C15。"""
        sg = np.log(np.where(np.isfinite(self.sigma[idx]) & (self.sigma[idx] > 0),
                             self.sigma[idx], np.nan))
        return np.nan_to_num(np.column_stack([sg, self.atr(idx)]), nan=0.0).astype(np.float32)

    def atr(self, idx: np.ndarray) -> np.ndarray:
        k = np.searchsorted(self.cidx15, idx, side="right") - 1
        k = np.clip(k, 0, len(self.atr15_rel) - 1)
        return np.nan_to_num(self.atr15_rel[k], nan=0.0)

    @staticmethod
    def summary(W: np.ndarray) -> np.ndarray:
        """(N,5,L) → 手工摘要（v 已對齊）。"""
        ret, body, up, lo, logv = (W[:, i, :] for i in range(5))
        L = ret.shape[1]
        feats = []
        for h in (5, 15, 30, 60, 240):
            hh = min(h, L)
            feats.append(ret[:, -hh:].sum(1))
        for h in (15, 60, 240):
            hh = min(h, L)
            feats.append(np.sqrt((ret[:, -hh:] ** 2).mean(1)))
        feats += [up.mean(1), lo.mean(1), body.mean(1), np.abs(body).mean(1),
                  logv[:, -15:].mean(1), logv.mean(1), np.abs(ret).max(1),
                  (ret > 0).mean(1)]
        return np.column_stack(feats).astype(np.float32)


# ── CNN ─────────────────────────────────────────────────────────────────────

def fit_cnn(Xtr, vtr, ytr, Xva, vva, seed=0, Etr=None, Eva=None):
    """Etr/Eva：(N,k) 額外標量接到 head（supp 變體）。"""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(5, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.head = nn.Linear(32 + 1 + k_extra, 1)

        def forward(self, x, v):
            return self.head(torch.cat([self.conv(x), v], 1)).squeeze(1)

    k_extra = 0 if Etr is None else Etr.shape[1]
    if Etr is not None:
        mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
        vtr = np.column_stack([vtr, (Etr - mu) / sd]).astype(np.float32)
        vva = np.column_stack([vva, (Eva - mu) / sd]).astype(np.float32)
    else:
        vtr, vva = vtr[:, None], vva[:, None]
    n = len(ytr)
    n_es = max(int(0.1 * n), 20)
    tr, es = slice(0, n - n_es), slice(n - n_es, n)   # 時間序尾 10% early-stop
    Xt = torch.tensor(Xtr)
    vt = torch.tensor(vtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    pos = float(ytr[tr].mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-3))
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    ntr = n - n_es
    for ep in range(60):
        net.train()
        perm = torch.randperm(ntr, generator=g)
        for b in range(0, ntr, 64):
            j = perm[b:b + 64]
            opt.zero_grad()
            loss = lossf(net(Xt[j], vt[j]), yt[j])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            l_es = float(lossf(net(Xt[es], vt[es]), yt[es]))
        if l_es < best - 1e-4:
            best, bad = l_es, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xva), torch.tensor(vva, dtype=torch.float32)).numpy(), ep + 1


# ── 主迴圈 ──────────────────────────────────────────────────────────────────

def null_p95(yva, score, arm, inp):
    key = (sum(ord(c) for c in arm) + sum(ord(c) for c in inp)) % 997
    aucs = []
    for dr in range(NULL_OFFSETS):
        rng = np.random.default_rng([12, key, dr])
        aucs.append(ovr_auc(rng.permutation(yva), score, 1))
    return float(np.nanpercentile(aucs, 95))


def gbdt_score(Xtr, ytr, Xva):
    clf = HistGradientBoostingClassifier(**GBDT_KW)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xva)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="只跑 F1 × 2 臂")
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS_ALL))
    ap.add_argument("--supp", action="store_true", help="改跑補充臂 INPUTS_SUPP")
    ap.add_argument("--planted", action="store_true", help="P1 supp-2：種植標籤量 φ 損失")
    ap.add_argument("--out", default=str(OUT_DIR / "wbr1_p1_cells.tsv"))
    args = ap.parse_args()
    if args.planted:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        main_planted(OUT_DIR / "wbr1_p1_planted.tsv"); return
    if args.supp:
        args.inputs = list(INPUTS_SUPP)
        if args.out == str(OUT_DIR / "wbr1_p1_cells.tsv"):
            args.out = str(OUT_DIR / "wbr1_p1_cells_supp.tsv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    caches = {1: load_cache(1), 15: load_cache(15)}
    book = RawBook()
    print(f"[load] caches d1 {len(caches[1][0])} d15 {len(caches[15][0])}; "
          f"raw {len(book.ts)} ({time.time() - t0:.0f}s)", flush=True)
    frozen = pd.read_csv(S6B_REPORTS / "stage6b_g2_pairdisc.tsv", sep="\t")
    frozen = {(r.arm, r.fold): r.auc for r in frozen.itertuples()}
    arms = [parse_arm(a) for a in ARMS]
    folds = FOLDS[:1] if args.smoke else FOLDS
    if args.smoke:
        arms = arms[:2]
    rows = []
    for fold in folds:
        sls = {d: load_slices(fold, d, caches[d]) for d in (1, 15)}
        trigs = {(d, s): pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_trigs_{fold}_{s}_d{d}.parquet")
            for d in (1, 15) for s in ("train", "valid")}
        for a in arms:
            d = a["delta"]
            samp = {}
            for s in ("train", "valid"):
                itr, vv, yy = trig_samples(trigs[(d, s)], a["col"],
                                           sls[d][s]["pos"], sls[d][s]["ok"])
                # 觸發 grid ts → raw 1-min 列（進場價所在 bar）
                g = trigs[(d, s)]
                g = g[g["col"] == a["col"]]
                s_arr = g["s"].to_numpy(int)
                m = sls[d][s]["ok"][s_arr]
                ts_ns = sls[d][s]["ts"][s_arr[m]].astype("datetime64[ns]").astype(np.int64)
                # 對齊保證來自 locate() 內的 assert ok.mean() > 0.999，故 ok 不另存
                ridx, _ = book.locate(ts_ns)
                samp[s] = dict(pos=itr, v=vv, y=yy, ridx=ridx)
            tr, va = samp["train"], samp["valid"]
            ytr, yva = tr["y"], va["y"]
            if len(ytr) < 40 or yva.sum() < 10 or (yva == 0).sum() < 10:
                print(f"  [skip] {a['arm']} {fold} insufficient")
                continue
            feats = {}
            feats["FEAT"] = (np.column_stack([caches[d][1][tr["pos"]], tr["v"]]),
                             np.column_stack([caches[d][1][va["pos"]], va["v"]]))
            feats["VOL"] = (np.column_stack([book.atr(tr["ridx"]), tr["v"]]),
                            np.column_stack([book.atr(va["ridx"]), va["v"]]))
            W = {L: (book.window(tr["ridx"], tr["v"], L),
                     book.window(va["ridx"], va["v"], L)) for L in WINDOWS}
            feats["RAWSUM"] = (np.column_stack([book.summary(W[240][0]), tr["v"]]),
                               np.column_stack([book.summary(W[240][1]), va["v"]]))
            lev = (book.level(tr["ridx"]), book.level(va["ridx"]))
            feats["RAWSUMV"] = (np.column_stack([feats["RAWSUM"][0], lev[0]]),
                                np.column_stack([feats["RAWSUM"][1], lev[1]]))
            for L in WINDOWS:
                flat = (np.column_stack([W[L][0].reshape(len(ytr), -1), tr["v"]]),
                        np.column_stack([W[L][1].reshape(len(yva), -1), va["v"]]))
                feats[f"RAW{L}"] = flat
                feats[f"RAWV{L}"] = (np.column_stack([flat[0], lev[0]]),
                                     np.column_stack([flat[1], lev[1]]))
                feats[f"COMB{L}"] = (np.column_stack([feats["FEAT"][0], flat[0][:, :-1]]),
                                     np.column_stack([feats["FEAT"][1], flat[1][:, :-1]]))
            for inp in args.inputs:
                t1 = time.time()
                extra = {}
                if inp.startswith("CNN"):
                    supp = inp.startswith("CNNV")
                    L = int(inp[4:] if supp else inp[3:])
                    score, ep = fit_cnn(W[L][0], tr["v"].astype(np.float32), ytr,
                                        W[L][1], va["v"].astype(np.float32),
                                        Etr=lev[0] if supp else None,
                                        Eva=lev[1] if supp else None)
                    extra["epochs"] = ep
                else:
                    Xtr, Xva = feats[inp]
                    score = gbdt_score(Xtr, ytr, Xva)
                auc = ovr_auc(yva, score, 1)
                p95 = null_p95(yva, score, a["arm"], inp)
                row = dict(arm=a["arm"], fold=fold, input=inp, n_tr=len(ytr),
                           n_va=len(yva), n_va_good=int(yva.sum()),
                           n_va_bad=int((yva == 0).sum()),
                           auc=round(auc, 4), auc_null_p95=round(p95, 4),
                           sep=int(auc > p95),
                           frozen_auc=frozen.get((a["arm"], fold), float("nan")),
                           gap_win240=book.n_gap(va["ridx"], 240), **extra)
                if inp == "VOL":
                    row["atr_rank_auc"] = round(ovr_auc(yva, book.atr(va["ridx"]), 1), 4)
                rows.append(row)
                print(f"  {a['arm']} {fold} {inp:7s} AUC {auc:.4f} (p95 {p95:.4f})"
                      f"{' frozen ' + str(row['frozen_auc']) if inp == 'FEAT' else ''}"
                      f" [{time.time() - t1:.0f}s]", flush=True)
                pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    print(f"[done] {args.out} rows {len(rows)} total {time.time() - t0:.0f}s")



# ── P1 supp-2：種植標籤（Y = raw 視窗的確定函數，不涉未來）量 φ 的損失 ─────────
# 用戶 2026-09-18 裁決「把 φ 有損從 X 無 Y 的陰影裡拉出來單獨檢驗」。
# 樣本 = 六個 d1W60 臂觸發點的聯集（同折、去重）；Y_k 由進場前 240 根 raw 定義
# （未方向對齊，v=+1），門檻取 train 分位；讀出器 FEAT / RAWV240 / RAWSUMV / CNNV240。

PLANTED = {
    "mom60_top20":   "60 根累積 log 報酬 ≥ train p80（粗尺度動量；v5 有 MS_Return_30/240）",
    "hi240_last10":  "240 根最高收盤落在最後 10 根（細時序位置）",
    "three_body":    "最後 3 根實體同號且 |body| > 0.5σ（K 線微結構）",
    "rv15_240_hi":   "RV_15 / RV_240 ≥ 1.5（相對 vol 結構；v5 有 Volatility_Ratio）",
    "sigma_top20":   "σ₂₄₀ ≥ train p80（絕對 vol 水位；控制）",
    "wick_up15":     "最後 15 根 (上影 − 下影) 均值 ≥ train p70（影線不對稱；v5 有 WickAsym）",
}


def planted_raw(W, lev):
    """W (N,5,240) 未對齊通道；lev (N,2) = [log σ, ATR]。回傳 dict name → 連續統計量。"""
    ret, body, up, lo, logv = (W[:, i, :] for i in range(5))
    sig = np.exp(lev[:, 0])
    cum = np.cumsum(ret, axis=1)
    hi_idx = (cum).argmax(axis=1)
    last3 = body[:, -3:]
    return dict(
        mom60_top20=ret[:, -60:].sum(1),
        hi240_last10=(hi_idx >= 230).astype(float),
        three_body=((np.sign(last3) == np.sign(last3[:, :1])).all(1)
                    & (np.abs(last3) > 0.5).all(1)).astype(float),
        rv15_240_hi=np.sqrt((ret[:, -15:] ** 2).mean(1)) / np.sqrt((ret ** 2).mean(1) + 1e-12),
        sigma_top20=sig,
        wick_up15=(up[:, -15:] - lo[:, -15:]).mean(1),
    )


def planted_labels(stat_tr, stat_va):
    out = {}
    for k in PLANTED:
        a, b = stat_tr[k], stat_va[k]
        if k in ("hi240_last10", "three_body"):
            out[k] = (a > 0.5, b > 0.5)
        elif k == "rv15_240_hi":
            out[k] = (a >= 1.5, b >= 1.5)
        else:
            q = 0.7 if k == "wick_up15" else 0.8
            thr = np.quantile(a, q); out[k] = (a >= thr, b >= thr)
    return {k: (x.astype(int), y.astype(int)) for k, (x, y) in out.items()}


def main_planted(out_path):
    t0 = time.time()
    cache = load_cache(1); book = RawBook()
    rows = []
    for fold in FOLDS:
        sl = load_slices(fold, 1, cache)
        trig = {s: pd.read_parquet(REPO_ROOT / "Datas" / f"s6b_trigs_{fold}_{s}_d1.parquet")
                for s in ("train", "valid")}
        samp = {}
        for s in ("train", "valid"):
            g = trig[s][trig[s]["col"].isin([f"{src}_{ex}_n3_c40" for src in ("donch", "zz", "engulf")
                                             for ex in ("he", "mfe")])]
            s_arr = np.unique(g["s"].to_numpy(int))
            m = sl[s]["ok"][s_arr]; s_arr = s_arr[m]
            ts_ns = sl[s]["ts"][s_arr].astype("datetime64[ns]").astype(np.int64)
            ridx, _ = book.locate(ts_ns)
            ones = np.ones(len(s_arr))
            W = book.window(ridx, ones, 240); lev = book.level(ridx)
            samp[s] = dict(pos=sl[s]["pos"][s_arr], ridx=ridx, W=W, lev=lev,
                           stat=planted_raw(W, lev))
        labs = planted_labels(samp["train"]["stat"], samp["valid"]["stat"])
        tr, va = samp["train"], samp["valid"]
        feats = {
            "FEAT": (cache[1][tr["pos"]], cache[1][va["pos"]]),
            "RAWV240": (np.column_stack([tr["W"].reshape(len(tr["ridx"]), -1), tr["lev"]]),
                        np.column_stack([va["W"].reshape(len(va["ridx"]), -1), va["lev"]])),
            "RAWSUMV": (np.column_stack([book.summary(tr["W"]), tr["lev"]]),
                        np.column_stack([book.summary(va["W"]), va["lev"]])),
        }
        for k, (ytr, yva) in labs.items():
            if min(ytr.sum(), (ytr == 0).sum(), yva.sum(), (yva == 0).sum()) < 20:
                print(f"  [skip] {fold} {k} pos {ytr.sum()}/{yva.sum()}"); continue
            for inp in ("FEAT", "RAWV240", "RAWSUMV", "CNNV240"):
                t1 = time.time()
                if inp == "CNNV240":
                    score, _ = fit_cnn(tr["W"], np.ones(len(ytr), np.float32), ytr, va["W"],
                                       np.ones(len(yva), np.float32), Etr=tr["lev"], Eva=va["lev"])
                else:
                    score = gbdt_score(feats[inp][0], ytr, feats[inp][1])
                auc = ovr_auc(yva, score, 1)
                rows.append(dict(label=k, fold=fold, input=inp, n_tr=len(ytr), n_va=len(yva),
                                 pos_rate_va=round(float(yva.mean()), 3), auc=round(auc, 4)))
                print(f"  {fold} {k:14s} {inp:8s} AUC {auc:.4f} (n_tr {len(ytr)}, pos {yva.mean():.2f}) [{time.time()-t1:.0f}s]", flush=True)
                pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    print(f"[planted done] {out_path} total {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
