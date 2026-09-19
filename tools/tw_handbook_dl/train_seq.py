"""B-layer trainer: 5-min bin path sequence encoders (TCN / Transformer / GRU) with the A-layer
concatenated at the readout (design.md §3.2 / §4 / §5; P2, single change vs HD002 = add the B layer).

Sequence cache (built once, `--build-cache`): for every hygiene cell (date, sym) the 48 bins
(09:00, 13:00] x 9 channels of design §3.2 --
    o h l c vwap : bin price / previous close (1min track) - 1   (NaN before the first print -> 0, empty = 1)
    lv           : log((v + 1) / (med20 same-bin v + 1))         med20 = rolling 20-day median over the
    nr           : n / med20 same-bin n  (clipped 0..10)          prior days (shift(1)), per symbol per bin
    rs           : (h - l) / vwap
    empty        : 1 where the bin had no print
stored as float32 `Datas/tw_hd_seq_{tau_tag}.npz` (X, date, sym, channels).  The cache holds the
hygiene superset of every leg's pool so the same file serves the intraday legs (truncate bins).

Model: encoder(seq) -> 64-d embedding ⊕ z-scored A layer (79 cols) -> MLP 128 -> 3-class head
(CE, class weight = inverse prior); score = P(net > +c).  z-scores (sequence channels and A columns)
are fitted on inner-train only, per fold, and reused for the TRAIN refit.
Protocol per fold = `train_gbdt.run_variant`: inner-train fit with early stopping on inner-val loss
(patience 5, <= 30 epochs) -> best epoch -> TRAIN refit for the same number of epochs -> TEST face;
hold-out names removed from every training set, scoring on the full pool.
Control arms: fixed_epoch (10 epochs, no ES), shuffle (label permuted within day), positive control
(two A columns, rank-pct), junk = the sequences permuted among the same day's names (A layer kept;
TEST face scored with the inner-train model, no refit).  Contribution block: inner-val rank-IC with
the B embedding zeroed / the A layer zeroed / each channel zeroed.

    uv run --no-sync python -m tools.tw_handbook_dl.train_seq --build-cache --tau 13:00
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_tristate.common import prev_close_panel  # noqa: E402
from tools.tw_handbook_dl.build_bins import OUT_PREFIX, TAU_BINS, load_year, year_path  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading, holdout_names  # noqa: E402
from tools.tw_handbook_dl.legs import load_base  # noqa: E402
from tools.tw_handbook_dl.panel import FoldScores, daily_spearman  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import make_label, tail_label, to_panel  # noqa: E402

DATAS = os.path.join(PROJECT_ROOT, "Datas")
YEARS = range(2019, 2027)
CHANNELS = ("o", "h", "l", "c", "vwap", "lv", "nr", "rs", "empty")
MED_WINDOW, MED_MINP = 20, 10
# training (design §3.2, frozen)
LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE, FIXED_EPOCHS = 1e-3, 1e-4, 1024, 30, 5, 10
EMB, MLP_HIDDEN, DROPOUT = 64, 128, 0.1
A_CLIP = 10.0
MODELS = ("tcn", "transformer", "gru", "mlp")     # mlp = A-only readout (sequence ignored; non-preregistered disambiguation arm)


def cache_path(tau: str) -> str:
    return os.path.join(DATAS, f"tw_hd_seq_{tau.replace(':', '')}.npz")


# ── cache build ────────────────────────────────────────────────────────────
def _rolling_prev_median(a: np.ndarray) -> np.ndarray:
    """(dates x syms) -> rolling median over the prior MED_WINDOW days (shift 1), NaN-aware."""
    return pd.DataFrame(a).rolling(MED_WINDOW, min_periods=MED_MINP).median().shift(1).to_numpy(dtype=np.float32)


def build_cache(tau: str = "13:00", prefix: str = OUT_PREFIX, years=YEARS, verbose: bool = True) -> str:
    t0 = time.time()
    nb = TAU_BINS[tau]
    idx, cols, cp, pools, _ = load_base()
    hyg = pools["hygiene"].reindex(index=idx, columns=cols).fillna(False).astype(bool).to_numpy()
    prev = prev_close_panel(idx, cols).to_numpy(dtype=np.float64)
    di = pd.Series(np.arange(len(idx)), index=idx)
    ci = pd.Series(np.arange(len(cols)), index=cols)
    V3 = np.full((len(idx), len(cols), nb), np.nan, np.float32)      # every cell's bin volume (med20 reference)
    N3 = np.full((len(idx), len(cols), nb), np.nan, np.float32)
    parts = []
    for y in years:
        if not os.path.exists(year_path(y, prefix)):
            continue
        d = load_year(y, prefix, n_bins=nb, ffill=True)
        B = d["bins"]
        cells = d["index"]
        dpos = di.reindex(cells.get_level_values(0)).to_numpy()
        cpos = ci.reindex(cells.get_level_values(1)).to_numpy()
        inside = ~np.isnan(dpos) & ~np.isnan(cpos)
        dpos, cpos = dpos[inside].astype(int), cpos[inside].astype(int)
        B = {k: v[inside] for k, v in B.items()}
        V3[dpos, cpos, :] = B["v"]
        N3[dpos, cpos, :] = B["n"]
        keep = hyg[dpos, cpos]
        pv = prev[dpos[keep], cpos[keep]][:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            px = {k: (B[k][keep] / pv - 1.0) for k in ("o", "h", "l", "c", "vwap")}
            rs = (B["h"][keep] - B["l"][keep]) / B["vwap"][keep]
        parts.append(dict(dpos=dpos[keep], cpos=cpos[keep], v=B["v"][keep].astype(np.float32), n=B["n"][keep].astype(np.float32),
                          empty=B["empty"][keep].astype(np.float32), rs=rs.astype(np.float32),
                          **{k: v.astype(np.float32) for k, v in px.items()}))
        if verbose:
            print(f"  {y}: cells {len(cells):,} kept (hygiene) {int(keep.sum()):,} ({time.time()-t0:.0f}s)", flush=True)
        del d, B
    MV = np.empty_like(V3)
    MN = np.empty_like(N3)
    for b in range(nb):
        MV[:, :, b] = _rolling_prev_median(V3[:, :, b])
        MN[:, :, b] = _rolling_prev_median(N3[:, :, b])
    if verbose:
        print(f"  med20 same-bin references done ({time.time()-t0:.0f}s)", flush=True)
    del V3, N3
    dpos = np.concatenate([p["dpos"] for p in parts])
    cpos = np.concatenate([p["cpos"] for p in parts])
    order = np.lexsort((cpos, dpos))
    dpos, cpos = dpos[order], cpos[order]
    N = len(dpos)
    X = np.zeros((N, nb, len(CHANNELS)), np.float32)
    cat = lambda k: np.concatenate([p[k] for p in parts])[order]  # noqa: E731
    for j, k in enumerate(("o", "h", "l", "c", "vwap")):
        X[:, :, j] = np.nan_to_num(cat(k), nan=0.0)               # no print yet -> at the previous close
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.log((cat("v") + 1.0) / (MV[dpos, cpos, :] + 1.0))
        nr = cat("n") / MN[dpos, cpos, :]
    X[:, :, 5] = np.nan_to_num(lv, nan=0.0)                       # no 20-day history -> ratio 1
    X[:, :, 6] = np.clip(np.nan_to_num(nr, nan=1.0, posinf=10.0), 0.0, 10.0)
    X[:, :, 7] = np.nan_to_num(cat("rs"), nan=0.0)
    X[:, :, 8] = cat("empty")
    dup = np.zeros(N, bool)
    dup[1:] = (dpos[1:] == dpos[:-1]) & (cpos[1:] == cpos[:-1])
    if dup.any():
        X, dpos, cpos = X[~dup], dpos[~dup], cpos[~dup]
    out = cache_path(tau)
    np.savez(out, X=X, date=idx.to_numpy()[dpos], sym=np.asarray(cols, dtype="U12")[cpos], channels=np.array(CHANNELS),
             tau=tau, n_bins=nb, built=str(pd.Timestamp.now()))
    if verbose:
        print(f"  saved {out}: X {X.shape} float32 ({X.nbytes/1e9:.2f} GB) | {time.time()-t0:.0f}s", flush=True)
    return out


# ── rows: the cache joined with the leg (labels, A layer, faces) ───────────
class Rows:
    """All hygiene cells of the cache, with the A layer, the leg label and the face bookkeeping
    aligned row-by-row.  Tensors live on the GPU once per process."""

    def __init__(self, tau: str, A: dict[str, pd.DataFrame], names: list[str], R: pd.DataFrame, ok: pd.DataFrame,
                 c_bps: float, G: Grading, device: str = "cuda", verbose: bool = True, cache_tau: str | None = None):
        import torch
        t0 = time.time()
        z = np.load(cache_path(cache_tau or tau))
        self.channels = list(z["channels"])
        X = z["X"]
        nb = TAU_BINS[tau]
        if X.shape[1] > nb:              # intraday legs (P4): the 13:00 cache truncated to the bins known at tau
            X = np.ascontiguousarray(X[:, :nb, :])
        elif X.shape[1] < nb:
            raise ValueError(f"cache {cache_path(cache_tau or tau)} holds {X.shape[1]} bins < {nb} needed at tau {tau}")
        self.index = pd.MultiIndex.from_arrays([pd.to_datetime(z["date"]), pd.Index(z["sym"]).astype(str)], names=["date", "sym"])
        idx, cols = R.index, R.columns
        di = pd.Series(np.arange(len(idx)), index=idx)
        ci = pd.Series(np.arange(len(cols)), index=cols)
        self.dpos = di.reindex(self.index.get_level_values(0)).to_numpy()
        self.cpos = ci.reindex(self.index.get_level_values(1)).to_numpy()
        inside = ~np.isnan(self.dpos) & ~np.isnan(self.cpos)
        X, self.index = X[inside], self.index[inside]
        self.dpos, self.cpos = self.dpos[inside].astype(int), self.cpos[inside].astype(int)
        self.N = len(self.index)
        self.names = names
        Am = np.stack([A[n].to_numpy(dtype=np.float32)[self.dpos, self.cpos] for n in names], axis=1)
        y = make_label("cls", R, ok, c_bps).to_numpy(dtype=np.float32)[self.dpos, self.cpos]
        self.y = np.where(np.isnan(y), -1, y).astype(np.int64)
        self.a_ok = np.isfinite(Am).mean(axis=1) >= 0.5                 # stack rule of train_gbdt
        self.row_ok = (self.y >= 0) & self.a_ok
        self.holdout = holdout_names(cols).to_numpy()[self.cpos]
        self.net = (R - c_bps / 1e4).to_numpy(dtype=np.float32)[self.dpos, self.cpos]
        self.device = device
        self.X = torch.from_numpy(X).to(device)
        self.A = torch.from_numpy(Am).to(device)
        self.yt = torch.from_numpy(self.y).to(device)
        self.n_idx = len(idx)
        if verbose:
            print(f"  rows: cache {self.N:,} cells | labelled & A-ok {int(self.row_ok.sum()):,} | "
                  f"X {tuple(self.X.shape)} on {device} | {time.time()-t0:.0f}s", flush=True)

    def rows(self, days: pd.DatetimeIndex, exclude_holdout: bool, idx: pd.DatetimeIndex) -> np.ndarray:
        m = np.zeros(self.n_idx, bool)
        m[idx.get_indexer(days)] = True
        sel = m[self.dpos] & self.row_ok
        if exclude_holdout:
            sel &= ~self.holdout
        return np.flatnonzero(sel)

    def cells(self, rows: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(index=self.index[rows])


def permute_within_day(rows: np.ndarray, dpos: np.ndarray, rng) -> np.ndarray:
    """Sequence row used for each row, permuted among the rows of the same day (junk arm)."""
    order = np.argsort(dpos[rows], kind="stable")
    sr = rows[order]
    d = dpos[sr]
    bounds = np.flatnonzero(np.diff(d)) + 1
    out = sr.copy()
    for seg in np.split(np.arange(len(sr)), bounds):
        out[seg] = sr[rng.permutation(seg)]
    seq = np.empty_like(rows)
    seq[order] = out
    return seq


# ── models ─────────────────────────────────────────────────────────────────
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_model(kind: str, c_in: int, n_a: int, T: int):
    torch, nn = _torch()

    class CausalBlock(nn.Module):
        def __init__(self, ch, k, d):
            super().__init__()
            self.pad = nn.ConstantPad1d(((k - 1) * d, 0), 0.0)
            self.c1 = nn.Conv1d(ch, ch, k, dilation=d)
            self.c2 = nn.Conv1d(ch, ch, k, dilation=d)
            self.act, self.drop = nn.GELU(), nn.Dropout(DROPOUT)

        def forward(self, x):
            h = self.drop(self.act(self.c1(self.pad(x))))
            h = self.drop(self.act(self.c2(self.pad(h))))
            return x + h

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, EMB, 1)
            self.blocks = nn.Sequential(*[CausalBlock(EMB, 3, d) for d in (1, 2, 4, 8)])

        def forward(self, x):                       # (B, T, C) -> (B, EMB): last (causal) step
            return self.blocks(self.inp(x.transpose(1, 2)))[:, :, -1]

    class Trans(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(c_in, EMB)
            self.pos = nn.Parameter(torch.zeros(1, T, EMB))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(EMB, nhead=4, dim_feedforward=2 * EMB, dropout=DROPOUT, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(EMB)

        def forward(self, x):
            return self.norm(self.enc(self.inp(x) + self.pos)).mean(dim=1)

    class GRUEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(c_in, EMB, num_layers=1, batch_first=True)

        def forward(self, x):
            _, h = self.gru(x)
            return h[-1]

    class NoSeq(nn.Module):
        """A-only readout: the sequence is ignored (embedding = 0), everything else identical."""
        def forward(self, x):
            return x.new_zeros(x.shape[0], EMB)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = {"tcn": TCN, "transformer": Trans, "gru": GRUEnc, "mlp": NoSeq}[kind]()
            self.head = nn.Sequential(nn.Linear(EMB + n_a, MLP_HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(MLP_HIDDEN, 3))

        def forward(self, x, a, drop_b: bool = False, drop_a: bool = False):
            e = self.enc(x)
            if drop_b:
                e = torch.zeros_like(e)
            if drop_a:
                a = torch.zeros_like(a)
            return self.head(torch.cat([e, a], dim=1))

    return Net()


# ── normalisation, batches, training ───────────────────────────────────────
class Scaler:
    """Per-channel (sequence) and per-column (A) z-scores fitted on the training rows only."""

    def __init__(self, D: Rows, rows: np.ndarray, seq_rows: np.ndarray | None = None):
        torch, _ = _torch()
        sr = rows if seq_rows is None else seq_rows
        with torch.no_grad():
            xs = D.X[torch.from_numpy(sr).to(D.device)]
            self.mu = xs.mean(dim=(0, 1))
            self.sd = xs.std(dim=(0, 1)).clamp_min(1e-6)
            a = D.A[torch.from_numpy(rows).to(D.device)]
            self.amu = torch.nanmean(a, dim=0)
            asd = torch.sqrt(torch.nanmean((a - self.amu) ** 2, dim=0))
            self.asd = torch.nan_to_num(asd, nan=1.0).clamp_min(1e-6)
            del xs, a

    def batch(self, D: Rows, rows_t, seq_t, zero_channels=()):
        torch, _ = _torch()
        x = (D.X[seq_t] - self.mu) / self.sd
        for c in zero_channels:
            x[:, :, c] = 0.0
        a = torch.nan_to_num((D.A[rows_t] - self.amu) / self.asd, nan=0.0).clamp(-A_CLIP, A_CLIP)
        return x, a


def class_weights(y: np.ndarray):
    torch, _ = _torch()
    cnt = np.bincount(y, minlength=3).astype(float)
    w = len(y) / (3.0 * np.maximum(cnt, 1.0))
    return torch.tensor(w, dtype=torch.float32)


def fit_seq(kind: str, D: Rows, sc: Scaler, rows_tr: np.ndarray, y_tr: np.ndarray, seq_tr: np.ndarray | None = None,
            rows_va: np.ndarray | None = None, y_va: np.ndarray | None = None, seq_va: np.ndarray | None = None,
            seed: int = 0, n_fixed: int | None = None, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
            verbose: bool = False):
    """Returns (model, best_epoch, val_curve).  With `n_fixed` there is no early stopping."""
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = D.device
    model = build_model(kind, D.X.shape[2], D.A.shape[1], D.X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    wt = class_weights(y_tr).to(dev)
    crit = nn.CrossEntropyLoss(weight=wt)
    rows_t = torch.from_numpy(rows_tr).to(dev)
    seq_t = torch.from_numpy(seq_tr if seq_tr is not None else rows_tr).to(dev)
    y_t = torch.from_numpy(y_tr).to(dev)
    n = len(rows_tr)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    n_ep = int(n_fixed) if n_fixed is not None else max_epochs
    best_loss, best_ep, best_state, bad, curve = np.inf, n_ep, None, 0, []
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            x, a = sc.batch(D, rows_t[b], seq_t[b])
            loss = crit(model(x, a), y_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if n_fixed is None and rows_va is not None:
            vl = val_loss(model, D, sc, rows_va, y_va, seq_va, wt)
            curve.append(vl)
            if vl < best_loss - 1e-5:
                best_loss, best_ep, bad = vl, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if verbose:
                print(f"      ep {ep:2d} val loss {vl:.4f} best {best_ep}", flush=True)
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, curve


def val_loss(model, D: Rows, sc: Scaler, rows: np.ndarray, y: np.ndarray, seq: np.ndarray | None, wt) -> float:
    torch, nn = _torch()
    crit = nn.CrossEntropyLoss(weight=wt, reduction="sum")
    dev = D.device
    rows_t = torch.from_numpy(rows).to(dev)
    seq_t = torch.from_numpy(seq if seq is not None else rows).to(dev)
    y_t = torch.from_numpy(y).to(dev)
    tot = 0.0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            x, a = sc.batch(D, rows_t[i:i + 8192], seq_t[i:i + 8192])
            tot += float(crit(model(x, a), y_t[i:i + 8192]))
    return tot / max(len(rows), 1)


def score_rows(model, D: Rows, sc: Scaler, rows: np.ndarray, seq: np.ndarray | None = None, drop_b=False, drop_a=False,
               zero_channels=()) -> np.ndarray:
    """P(net > +c) for each row."""
    torch, _ = _torch()
    dev = D.device
    rows_t = torch.from_numpy(rows).to(dev)
    seq_t = torch.from_numpy(seq if seq is not None else rows).to(dev)
    out = np.empty(len(rows), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            x, a = sc.batch(D, rows_t[i:i + 8192], seq_t[i:i + 8192], zero_channels)
            p = torch.softmax(model(x, a, drop_b=drop_b, drop_a=drop_a), dim=1)[:, 2]
            out[i:i + 8192] = p.float().cpu().numpy()
    return out


def panel_of(D: Rows, rows: np.ndarray, vals: np.ndarray, days, cols) -> pd.DataFrame:
    return to_panel(vals, D.cells(rows), days, cols)


# ── one variant, all folds, all arms (mirrors train_gbdt.run_variant) ──────
def run_variant_seq(kind: str, D: Rows, R: pd.DataFrame, ok: pd.DataFrame, c_bps: float, G: Grading, seed: int = 0,
                    n_junk: int = 20, light: bool = False, tail_for_prec: pd.DataFrame | None = None,
                    max_epochs: int = MAX_EPOCHS, folds=None, verbose: bool = True, progress=None) -> dict:
    """Returns {'main': [FoldScores], 'fixed_epoch': [FoldScores], 'junk': [[FoldScores]], 'scalars': {...},
    'best_iter': [...], 'gain': Series (inner-val IC deltas: B / A / channel ablations), 'curves': [...],
    'timing': {...}}."""
    rng = np.random.default_rng(seed)
    idx, cols = R.index, R.columns
    ytail = tail_for_prec if tail_for_prec is not None else tail_label(R, ok)
    out = {"main": [], "fixed_epoch": [], "junk": [[] for _ in range(n_junk)], "best_iter": [], "gain": {}, "curves": [],
           "timing": {}}
    sh_ic, pc_ic, contrib = [], [], []
    net_pan = R - c_bps / 1e4
    for f in (folds or G.folds):
        tf = time.time()
        it, iv, tr, te = (G.days(f, x) for x in ("inner_train", "inner_val", "train", "test"))
        r_it, r_iv, r_tr = D.rows(it, True, idx), D.rows(iv, True, idx), D.rows(tr, True, idx)
        r_iv_all, r_te_all = D.rows(iv, False, idx), D.rows(te, False, idx)      # scoring: all names
        y_it, y_iv, y_tr = D.y[r_it], D.y[r_iv], D.y[r_tr]
        sc = Scaler(D, r_it)
        # main: inner-train fit + ES -> inner-val; TRAIN refit with the same epochs -> TEST
        m, best, curve = fit_seq(kind, D, sc, r_it, y_it, None, r_iv, y_iv, None, seed, max_epochs=max_epochs)
        s_iv = panel_of(D, r_iv_all, score_rows(m, D, sc, r_iv_all), iv, cols)
        m2, _, _ = fit_seq(kind, D, sc, r_tr, y_tr, seed=seed, n_fixed=best)
        s_te = panel_of(D, r_te_all, score_rows(m2, D, sc, r_te_all), te, cols)
        out["main"].append(FoldScores(f.k, s_iv, s_te, ytail, best))
        out["best_iter"].append(best)
        out["curves"].append(curve)
        t_main = time.time() - tf
        # fixed-epoch (ES pricing): 10 epochs, no ES, same faces
        mf, _, _ = fit_seq(kind, D, sc, r_it, y_it, seed=seed, n_fixed=FIXED_EPOCHS)
        mf2, _, _ = fit_seq(kind, D, sc, r_tr, y_tr, seed=seed, n_fixed=FIXED_EPOCHS)
        out["fixed_epoch"].append(FoldScores(f.k, panel_of(D, r_iv_all, score_rows(mf, D, sc, r_iv_all), iv, cols),
                                             panel_of(D, r_te_all, score_rows(mf2, D, sc, r_te_all), te, cols), ytail))
        # contribution block (inner-val, inner-train model): IC with B / A / single channels zeroed
        ok_iv = ok.loc[iv] & s_iv.notna()
        ic_full = float(daily_spearman(s_iv, net_pan.loc[iv], ok_iv).mean())
        cb = {"full": ic_full}
        for tag, kw in (("drop_B", dict(drop_b=True)), ("drop_A", dict(drop_a=True))):
            s_ = panel_of(D, r_iv_all, score_rows(m, D, sc, r_iv_all, **kw), iv, cols)
            cb[tag] = float(daily_spearman(s_, net_pan.loc[iv], ok_iv).mean())
        for c, ch in enumerate(D.channels):
            s_ = panel_of(D, r_iv_all, score_rows(m, D, sc, r_iv_all, zero_channels=(c,)), iv, cols)
            cb[f"zero_{ch}"] = float(daily_spearman(s_, net_pan.loc[iv], ok_iv).mean())
        contrib.append(cb)
        if light:
            out["timing"][f.k] = time.time() - tf
            if verbose:
                print(f"    fold {f.k}: rows it {len(r_it):,} tr {len(r_tr):,} te {len(r_te_all):,} | best_epoch {best} "
                      f"| IC iv {ic_full:+.4f} (drop_B {cb['drop_B']:+.4f} drop_A {cb['drop_A']:+.4f}) | main {t_main:.0f}s fold {time.time()-tf:.0f}s (light)", flush=True)
            if progress:
                progress(f.k)
            continue
        # label shuffle within day (leak tripwire) -> IC on inner-val vs the TRUE net
        perm = lambda z: pd.Series(rng.permutation(z.to_numpy()), index=z.index)  # noqa: E731
        ysh = pd.Series(y_it, index=D.index[r_it]).groupby(level=0, group_keys=False).apply(perm).to_numpy()
        yshv = pd.Series(y_iv, index=D.index[r_iv]).groupby(level=0, group_keys=False).apply(perm).to_numpy()
        msh, _, _ = fit_seq(kind, D, sc, r_it, ysh, None, r_iv, yshv, None, seed, max_epochs=max_epochs)
        ssh = panel_of(D, r_iv_all, score_rows(msh, D, sc, r_iv_all), iv, cols)
        sh_ic.append(float(daily_spearman(ssh, net_pan.loc[iv], ok.loc[iv] & ssh.notna()).mean()))
        # positive control: synthetic 3-class label from two A columns (within-day rank-pct), IC vs z on inner-val
        A0, A1 = D.A[:, 0].cpu().numpy(), D.A[:, 1].cpu().numpy()
        rk = lambda vals, rows: pd.Series(vals[rows], index=D.index[rows]).groupby(level=0).rank(pct=True).fillna(0.5)  # noqa: E731
        z_it = 0.6 * rk(A0, r_it) + 0.4 * rk(A1, r_it) + 0.10 * rng.normal(size=len(r_it))
        z_iv = 0.6 * rk(A0, r_iv_all) + 0.4 * rk(A1, r_iv_all) + 0.10 * rng.normal(size=len(r_iv_all))
        r_ = z_it.groupby(level=0).rank(pct=True)
        y_pc = ((r_ > 2 / 3).astype(int) + (r_ > 1 / 3).astype(int)).to_numpy().astype(np.int64)
        mpc, _, _ = fit_seq(kind, D, sc, r_it, y_pc, seed=seed, n_fixed=FIXED_EPOCHS)
        spc = panel_of(D, r_iv_all, score_rows(mpc, D, sc, r_iv_all), iv, cols)
        zpan = panel_of(D, r_iv_all, z_iv.to_numpy(), iv, cols)
        pc_ic.append(float(daily_spearman(spc, zpan, ok.loc[iv] & spc.notna()).mean()))
        # junk: sequences permuted among the same day's names (A layer untouched); TEST scored with the inner-train model
        tj = time.time()
        for j in range(n_junk):
            q_it, q_iv = permute_within_day(r_it, D.dpos, rng), permute_within_day(r_iv, D.dpos, rng)
            q_iv_all, q_te_all = permute_within_day(r_iv_all, D.dpos, rng), permute_within_day(r_te_all, D.dpos, rng)
            scj = Scaler(D, r_it, q_it)
            mj, _, _ = fit_seq(kind, D, scj, r_it, y_it, q_it, r_iv, y_iv, q_iv, seed + j, max_epochs=max_epochs)
            out["junk"][j].append(FoldScores(f.k, panel_of(D, r_iv_all, score_rows(mj, D, scj, r_iv_all, q_iv_all), iv, cols),
                                             panel_of(D, r_te_all, score_rows(mj, D, scj, r_te_all, q_te_all), te, cols), ytail))
        out["timing"][f.k] = time.time() - tf
        if verbose:
            print(f"    fold {f.k}: rows it {len(r_it):,} tr {len(r_tr):,} te {len(r_te_all):,} | best_epoch {best} | "
                  f"IC iv {ic_full:+.4f} (drop_B {cb['drop_B']:+.4f} drop_A {cb['drop_A']:+.4f}) | shuffle IC {sh_ic[-1]:+.4f} | "
                  f"poscontrol IC {pc_ic[-1]:+.3f} | main {t_main:.0f}s junk {time.time()-tj:.0f}s fold {time.time()-tf:.0f}s", flush=True)
        if progress:
            progress(f.k)
    out["scalars"] = ({"shuffle_ic": float(np.median(sh_ic)), "poscontrol_ic": float(np.median(pc_ic))} if sh_ic else {})
    cdf = pd.DataFrame(contrib)
    out["contrib"] = cdf
    # 'gain' slot: inner-val IC lost when a block / channel is zeroed (fold median), as a share of the full IC
    full = cdf["full"].median()
    out["gain"] = pd.Series({k: float((full - cdf[k].median()) / full) if full else np.nan for k in cdf.columns if k != "full"}).sort_values(ascending=False)
    return out


def run_pseudo_seq(kind: str, D: Rows, R: pd.DataFrame, ok: pd.DataFrame, c_bps: float, G: Grading, seed: int = 0,
                   max_epochs: int = MAX_EPOCHS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Pseudo-test (design §2.2; geometry of train_gbdt.run_pseudo): DEV minus its last 41 + 175 days is the
    training set, the last 175 days the inner-val (ES / isotonic / theta), refit on all of DEV with the same
    epochs, score 2025-01-02..2026-08-06 once."""
    from tools.tw_handbook_dl.folds_hd import PURGE
    from tools.tw_xsec.folds import INNER_VAL_LEN
    idx, cols = R.index, R.columns
    dev = G.dev
    va = dev[-INNER_VAL_LEN:]
    tr = dev[:-(INNER_VAL_LEN + PURGE)]
    r_tr, r_va, r_all = D.rows(tr, True, idx), D.rows(va, True, idx), D.rows(dev, True, idx)
    r_va_all, r_ps = D.rows(va, False, idx), D.rows(G.pseudo, False, idx)
    sc = Scaler(D, r_tr)
    m, best, _ = fit_seq(kind, D, sc, r_tr, D.y[r_tr], None, r_va, D.y[r_va], None, seed, max_epochs=max_epochs)
    s_va = panel_of(D, r_va_all, score_rows(m, D, sc, r_va_all), va, cols)
    m2, _, _ = fit_seq(kind, D, sc, r_all, D.y[r_all], seed=seed, n_fixed=best)
    s_ps = panel_of(D, r_ps, score_rows(m2, D, sc, r_ps), G.pseudo, cols)
    return s_va, s_ps, va


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--tau", default="13:00", choices=list(TAU_BINS))
    ap.add_argument("--prefix", default=OUT_PREFIX)
    a = ap.parse_args()
    if a.build_cache:
        build_cache(a.tau, a.prefix)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
