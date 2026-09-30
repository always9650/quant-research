"""w1_resid1 — C6 modality: 1-min residual features at the W1 decision time (spec: autoresearch/w1_resid1/design.md).
PIT: only 1-min bars whose close time <= dec_time (= ts + 4h) are used. Volume from Datas/{SYM}_1min_OHLCV.npy (cached as minute ints).
Features (8): rv_1h_24h, rv_30m_24h, dr_1h, dr_4h, range_24h, ofi_1h, vol_burst_1h, jumps_4h."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.well_gen import ohlcv_npz                                               # noqa: E402

DATA_DIR = ROOT / "Datas"
CACHE = DATA_DIR / "wsat1_cache"
FEATS_C6 = ["rv_1h_24h", "rv_30m_24h", "dr_1h", "dr_4h", "range_24h", "ofi_1h", "vol_burst_1h", "jumps_4h"]


def load_1min_ohlcv(sym: str) -> dict:
    """minute-int 1-min OHLCV cache；npz 必須帶與現行來源檔相符的 sha256，否則 raise。

    防線本體在 `ohlcv_npz`（與 `wts1_common.load_1min()` 共用）。本函式是這個 npz 的**唯一建檔者**：
    npz 不存在時才建，且建檔時一併寫入來源 sha256；來源不符時不自動重建、也不安靜沿用。
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    f = ohlcv_npz.npz_path(CACHE, sym)
    src = ohlcv_npz.src_path(DATA_DIR, sym)
    if f.exists():
        return ohlcv_npz.load_checked(f, src)
    arr = np.load(src, allow_pickle=True)
    m = (pd.DatetimeIndex(arr[:, 0]).asi8 // 60_000_000_000).astype(np.int64)
    cols = [arr[:, i].astype(np.float64) for i in (1, 2, 3, 4, 5)]
    order = np.argsort(m, kind="stable"); m = m[order]; cols = [c[order] for c in cols]
    keep = np.concatenate([[True], np.diff(m) > 0])
    d = dict(m=m[keep], o=cols[0][keep], h=cols[1][keep], l=cols[2][keep], c=cols[3][keep], v=cols[4][keep])
    ohlcv_npz.save_with_source(f, src, d); return d


def build_c6(seg: pd.DataFrame):
    """→ (X (n_seg, 8) float32, staleness hours (minutes since the last available 1-min bar / 60))."""
    n = len(seg); X = np.full((n, len(FEATS_C6)), np.nan, np.float32); stale = np.full(n, np.nan)
    dec = (seg.dec_time.astype("int64") // 60_000_000_000).to_numpy()          # decision minute (bar close time)
    v_dir = seg.sig1.to_numpy()
    for sym, g in seg.groupby("sym"):
        p = load_1min_ohlcv(sym); m = p["m"]; c = p["c"]; o = p["o"]; h = p["h"]; l = p["l"]; vol = p["v"]
        close_min = m + 1                                                       # bar open m closes at m+1
        lr = np.concatenate([[0.0], np.diff(np.log(c))]); lr2 = lr * lr
        cs_lr = np.concatenate([[0.0], np.cumsum(lr)]); cs_lr2 = np.concatenate([[0.0], np.cumsum(lr2)])
        sv = np.sign(c - o) * vol; cs_sv = np.concatenate([[0.0], np.cumsum(sv)]); cs_v = np.concatenate([[0.0], np.cumsum(vol)])
        idx = g.index.to_numpy(); d = dec[idx]
        hi = np.searchsorted(close_min, d, side="right")                        # bars with close <= dec
        ok = hi >= 1441
        if not ok.any():
            continue
        def win(k):                                                            # index of the first bar inside the last k minutes (by count of bars)
            return np.maximum(hi - k, 0)
        i24, i4, i1, i30 = win(1440), win(240), win(60), win(30)
        rv24 = cs_lr2[hi] - cs_lr2[i24]; rv1 = cs_lr2[hi] - cs_lr2[i1]; rv30 = cs_lr2[hi] - cs_lr2[i30]
        r1 = cs_lr[hi] - cs_lr[i1]; r4 = cs_lr[hi] - cs_lr[i4]
        with np.errstate(divide="ignore", invalid="ignore"):
            X[idx, 0] = np.log(rv1 / rv24 * 24.0); X[idx, 1] = np.log(rv30 / rv24 * 48.0)
            X[idx, 2] = v_dir[idx] * r1; X[idx, 3] = v_dir[idx] * r4
            # 24h range / vol
            rng24 = np.empty(len(idx)); cl = np.empty(len(idx))
            for j, (a, b) in enumerate(zip(i24, hi)):
                if b - a < 1440:
                    rng24[j] = np.nan; cl[j] = np.nan; continue
                rng24[j] = (h[a:b].max() - l[a:b].min()); cl[j] = c[b - 1]
            X[idx, 4] = (rng24 / cl) / np.sqrt(rv24)
            X[idx, 5] = (cs_sv[hi] - cs_sv[i1]) / (cs_v[hi] - cs_v[i24])
            X[idx, 6] = np.log((cs_v[hi] - cs_v[i1]) / ((cs_v[hi] - cs_v[i24]) / 24.0))
            sig = np.sqrt(rv24 / 1440.0)
            jumps = np.empty(len(idx))
            for j, (a, b) in enumerate(zip(i4, hi)):
                jumps[j] = float((np.abs(lr[a:b]) > 3.0 * sig[j]).sum()) if np.isfinite(sig[j]) and sig[j] > 0 else np.nan
            X[idx, 7] = jumps
        stale[idx] = (d - close_min[np.maximum(hi - 1, 0)]) / 60.0
        X[idx[~ok]] = np.nan
    X[~np.isfinite(X)] = np.nan
    return X, stale
