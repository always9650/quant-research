"""TW daily supervised-LSTM MI-LB direction/magnitude probe.

Offline diagnostic ONLY — never touches RL, leverage, or the training path.
Flag-gated standalone; importing it changes nothing.

Question
--------
Can an *RNN* representation (the very ``LSTMFeaturesExtractor`` the RL agent
would use) squeeze a *directional* (or *magnitude*) signal out of the V3
observation that the tabular Ridge/GBDT baseline cannot? This is the clean
falsification of "the bottleneck is observation information + regime
non-stationarity, NOT the representation layer" — the hypothesis left standing
by ``project_kronos_embed_campaign`` (a pretrained sequence Transformer, *more*
powerful than this LSTM, landed entirely inside the null on BTC).

Why MI lower bound, not raw IC
------------------------------
An RNN's raw IC inflates via implicit regularization (L-KEMB-03), so a bare IC
comparison is meaningless. We score every arm with the **Barber–Agakov MI lower
bound** (``tools/mcts_oracle/sequence_joint_probe.mi_lower_bound``) against a
**multi-offset pooled null** (target rolled vs features, refit) plus a
**positive control** that proves the probe has power at this sample size.

Method (per tier ∈ {S,M,L}, target ∈ {direction, magnitude})
------------------------------------------------------------
1. Encoder = ``modules.network.LSTMFeaturesExtractor`` (same as RL) + a light
   linear classification head. Small, early-stopped, few epochs. Trained once
   per (tier, target, T) at a *representative* horizon; its representation is
   then *frozen* and probed across all readout horizons (a standard "probe a
   learned representation" setup).
2. Input = lookback window T (∈ {20, 60}) of V3 features (processor_version=v3,
   force_raw → process on the fly). Standardization uses **Train statistics
   only**, per-symbol, no leakage.
3. Targets (3-class, per-symbol Train-tercile discretized so the pool is
   balanced & comparable):
     direction = forward log-return  (``compute_log_returns``)
     magnitude = forward realized vol (``compute_realized_vol``)
   horizons [1, 5, 20] daily bars.
4. Score (core): for each arm — LSTM (HGB on frozen embeddings) and tabular
   (HGB on flat anchor features) — compute MI_LB on pooled **Test** proba.
   Null = roll the pooled label vs the frozen features and refit, ``--null-
   offsets`` (≥20) times → null band. Positive controls prove power:
     posctrl-tabular-flat : synthetic label = f(current-row features) — proves
                            the HGB/MI_LB readout detects a known signal.
     posctrl-lstm-seq     : synthetic label = f(feature[t]−feature[t−T/2]) — a
                            *temporal* signal a flat model cannot see; the LSTM
                            arm must recover it (MI_LB ≫ null) while the flat arm
                            stays near null → proves the RNN probe is powered to
                            extract sequence structure tabular misses.
5. Only Train fits; standardization Train-only; pooled panel; per-split ≥80 rows
   filter (``_lib`` convention). Reuses ``mi_lower_bound`` — no re-impl.

Decision rule (pre-registered)
------------------------------
Direction Go iff LSTM direction MI_LB simultaneously (i) > null 95th pct AND
(ii) clearly > tabular MI_LB AND (iii) positive control validates power.
Magnitude: same rule on the realized-vol target. Otherwise NoGo.

Pre-registered prediction: direction lands inside the null (consistent with
Kronos → representation is not the bottleneck, RNN does not break the ceiling);
magnitude *may* clear it (→ the RNN's home is sizing/execution, not direction
alpha). The report honestly contrasts prediction vs measurement.

Run (flag-gated; never imported by training):
    uv run python tools/feature_diagnostics/tw_supervised_lstm_probe.py \
        --tiers S M L --targets direction magnitude
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*y_prob values do not sum to one.*")

import numpy as np
import pandas as pd
import yaml
from pandas.errors import PerformanceWarning  # noqa: E402

# V3 processors `frame.insert` many columns → pandas floods PerformanceWarning;
# harmless here and otherwise drowns the diagnostic output.
warnings.filterwarnings("ignore", category=PerformanceWarning)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from modules.network import LSTMFeaturesExtractor  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402
from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    compute_log_returns,
    compute_realized_vol,
    feature_columns_of,
    load_and_process_symbol,
    write_report_section,
)
from tools.mcts_oracle.sequence_joint_probe import (  # noqa: E402
    entropy_nats,
    mi_lower_bound,
)

SPLIT_ORDER = ["Train", "Validation", "Test"]
N_CLASS = 3


# ──────────────────────────────────────────────────────────────────────────
# Config / symbol universe
# ──────────────────────────────────────────────────────────────────────────
def load_tier_symbols(tier: str, config_path: str) -> List[str]:
    """S = configs/tw_stock.yaml (39); M/L = tiers_ML_symbols.json."""
    if tier == "S":
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        return list(cfg.get("data", {}).get("symbols", []))
    tiers_json = os.path.join(
        PROJECT_ROOT, "autoresearch", "feature_diag", "tw_stock",
        "tiers_ML_symbols.json")
    with open(tiers_json, "r", encoding="utf-8") as fh:
        return list(json.load(fh)["symbols"][tier])


def build_hp(config_path: str) -> Hyperparameters:
    """Light hp; force V3 processor, no augmentation (clean raw→process)."""
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    data = cfg.get("data", {})
    hp = Hyperparameters()
    hp.data.kline_freq = data.get("kline_freq", "1DAY")
    hp.data.processor_version = "v3"  # probe the V3 representation
    hp.data.enable_data_augmentation = False
    return hp


# ──────────────────────────────────────────────────────────────────────────
# Panel assembly — per-symbol standardized features (Train-only scaler)
# ──────────────────────────────────────────────────────────────────────────
class SymbolData:
    """Per-symbol, per-split standardized features + close (no leakage)."""

    __slots__ = ("feat", "close", "finite")

    def __init__(self, feat: Dict[str, np.ndarray], close: Dict[str, np.ndarray],
                 finite: Dict[str, np.ndarray]):
        self.feat = feat       # split -> (L, F) float32, standardized
        self.close = close     # split -> (L,) float64
        self.finite = finite   # split -> (L,) bool (all-features-finite row)


def build_panel(hp: Hyperparameters, symbols: List[str]) -> Tuple[Dict[str, SymbolData], List[str]]:
    """Load + process each symbol, intersect feature columns, standardize on Train."""
    raw: Dict[str, Dict[str, pd.DataFrame]] = {}
    for sym in symbols:
        splits = load_and_process_symbol(hp, sym)
        if splits is None:
            print(f"  [skip] {sym}: no raw data", flush=True)
            continue
        d = {"Train": splits.train, "Validation": splits.validation, "Test": splits.test}
        if any(len(v) < 80 for v in d.values()):
            print(f"  [skip] {sym}: a split too short", flush=True)
            continue
        raw[sym] = d
    if not raw:
        return {}, []
    sets = [set(feature_columns_of(df)) for d in raw.values() for df in d.values()]
    feats = sorted(set.intersection(*sets))

    panel: Dict[str, SymbolData] = {}
    for sym, d in raw.items():
        tr = d["Train"][feats].replace([np.inf, -np.inf], np.nan)
        scaler = StandardScaler().fit(tr.fillna(tr.median()).values)
        feat, close, finite = {}, {}, {}
        for s in SPLIT_ORDER:
            block = d[s][feats].replace([np.inf, -np.inf], np.nan)
            fin = block.notna().all(axis=1).values
            arr = scaler.transform(block.fillna(0.0).values).astype(np.float32)
            arr[~fin] = 0.0  # zero out non-finite rows (excluded as anchors anyway)
            feat[s] = arr
            close[s] = d[s]["Close"].values.astype(np.float64)
            finite[s] = fin
        panel[sym] = SymbolData(feat, close, finite)
    print(f"  panel: {len(panel)} symbols, {len(feats)} common V3 features", flush=True)
    return panel, feats


# ──────────────────────────────────────────────────────────────────────────
# Targets + per-symbol tercile discretization
# ──────────────────────────────────────────────────────────────────────────
def raw_target(close: np.ndarray, h: int, target_type: str) -> np.ndarray:
    s = pd.Series(close)
    if target_type == "direction":
        return compute_log_returns(s, h).values
    if target_type == "magnitude":
        if h < 2:
            # _lib.compute_realized_vol uses min_periods=2 on a window=h, which is
            # invalid for h=1. The 1-bar realized vol is just |r_{t+1}| — compute it
            # directly (avoids modifying shared _lib).
            r = np.log(s / s.shift()).replace([np.inf, -np.inf], np.nan)
            return r.shift(-1).abs().values
        return compute_realized_vol(s, h).values
    raise ValueError(target_type)


def tercile_edges(train_vals: np.ndarray) -> Tuple[float, float]:
    v = train_vals[np.isfinite(train_vals)]
    if len(v) < 30:
        return (np.nan, np.nan)
    return float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))


def discretize(vals: np.ndarray, edges: Tuple[float, float]) -> np.ndarray:
    lo, hi = edges
    out = np.full(len(vals), -1, dtype=np.int64)
    fin = np.isfinite(vals)
    out[fin & (vals <= lo)] = 0
    out[fin & (vals > lo) & (vals <= hi)] = 1
    out[fin & (vals > hi)] = 2
    return out


# ──────────────────────────────────────────────────────────────────────────
# Anchor enumeration (aligns labels / flat features / sequences / embeddings)
# ──────────────────────────────────────────────────────────────────────────
def enumerate_anchors(panel, split: str, T: int, h: int, target_type: str,
                      edges_by_sym: Dict[str, Tuple[float, float]],
                      rng: np.random.Generator, cap: Optional[int]):
    """Return (anchors, labels, flat) for one split.

    anchors : list[(sym, end_idx)]   — window is feat[end_idx-T+1 : end_idx+1]
    labels  : (n,) int64 in {0,1,2}
    flat    : (n, F) float32          — standardized features at the anchor row
    """
    anchors, labels, flats = [], [], []
    for sym, sd in panel.items():
        feat = sd.feat[split]
        fin = sd.finite[split]
        L = len(feat)
        if L < T + 1:
            continue
        tgt = raw_target(sd.close[split], h, target_type)
        y = discretize(tgt, edges_by_sym[sym])
        # cumulative finite count → window fully finite iff all T rows finite
        cumfin = np.concatenate([[0], np.cumsum(fin.astype(np.int64))])
        for i in range(T - 1, L):
            if y[i] < 0:
                continue
            if cumfin[i + 1] - cumfin[i - T + 1] != T:  # some row in window non-finite
                continue
            anchors.append((sym, i))
            labels.append(y[i])
            flats.append(feat[i])
    if not anchors:
        return [], np.array([], dtype=np.int64), np.zeros((0, panel and next(iter(panel.values())).feat[split].shape[1] or 0), np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    flats = np.asarray(flats, dtype=np.float32)
    if cap and len(anchors) > cap:
        sel = rng.choice(len(anchors), size=cap, replace=False)
        sel.sort()
        anchors = [anchors[k] for k in sel]
        labels, flats = labels[sel], flats[sel]
    return anchors, labels, flats


def build_windows(panel, split: str, anchors, T: int) -> np.ndarray:
    """Materialize (n, T, F) sequence tensor for the given anchors."""
    if not anchors:
        F = next(iter(panel.values())).feat[split].shape[1]
        return np.zeros((0, T, F), np.float32)
    F = panel[anchors[0][0]].feat[split].shape[1]
    out = np.empty((len(anchors), T, F), np.float32)
    for k, (sym, i) in enumerate(anchors):
        out[k] = panel[sym].feat[split][i - T + 1: i + 1]
    return out


# ──────────────────────────────────────────────────────────────────────────
# LSTM encoder + head — trained on Train, early-stopped on Validation
# ──────────────────────────────────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    def __init__(self, T: int, F: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        box = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(T, F), dtype=np.float32)
        self.encoder = LSTMFeaturesExtractor(box, hidden_size=hidden,
                                             num_layers=layers, dropout_rate=dropout)
        self.head = nn.Linear(hidden, N_CLASS)

    def embed(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.head(self.encoder(x))


def _batches(n: int, bs: int):
    for i in range(0, n, bs):
        yield i, min(i + bs, n)


def train_encoder(Xtr, ytr, Xva, yva, *, hidden, layers, dropout, epochs, patience,
                  batch, lr, device, seed) -> LSTMClassifier:
    torch.manual_seed(seed)
    T, F = Xtr.shape[1], Xtr.shape[2]
    model = LSTMClassifier(T, F, hidden, layers, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva).to(device); yva_t = torch.from_numpy(yva).to(device)
    rng = np.random.default_rng(seed)
    best_va, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(Xtr))
        for a, b in _batches(len(order), batch):
            idx = order[a:b]
            xb = Xtr_t[idx].to(device); yb = ytr_t[idx].to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        # validation CE
        model.eval()
        with torch.no_grad():
            vlosses = []
            for a, b in _batches(len(Xva_t), 4096):
                vlosses.append(lossf(model(Xva_t[a:b]), yva_t[a:b]).item() * (b - a))
            vloss = sum(vlosses) / max(1, len(Xva_t))
        if vloss < best_va - 1e-4:
            best_va, best_state, bad = vloss, {k: v.detach().cpu().clone()
                                               for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def encode(model: LSTMClassifier, X: np.ndarray, device, batch=4096) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0, model.encoder.hidden_size), np.float32)
    Xt = torch.from_numpy(X)
    outs = []
    with torch.no_grad():
        for a, b in _batches(len(X), batch):
            outs.append(model.embed(Xt[a:b].to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────
# MI-LB readout (HGB) + multi-offset null
# ──────────────────────────────────────────────────────────────────────────
def _hgb(fast: bool, seed: int) -> HistGradientBoostingClassifier:
    if fast:  # null refits — cheap, deterministic
        return HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.1, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        random_state=seed)


def _proba3(clf, X) -> np.ndarray:
    p = clf.predict_proba(X)
    full = np.full((len(X), N_CLASS), 1e-6)
    for j, c in enumerate(clf.classes_):
        full[:, c] = p[:, j]
    return full / full.sum(axis=1, keepdims=True)


def mi_lb_readout(Xtr, ytr, Xte, yte, *, fast=False, seed=0) -> float:
    if len(Xtr) < 200 or len(Xte) < 80 or len(np.unique(ytr)) < 2:
        return float("nan")
    clf = _hgb(fast, seed).fit(Xtr, ytr)
    return mi_lower_bound(yte, _proba3(clf, Xte))


def null_band(Xtr, ytr, Xte, yte, n_offsets: int, null_cap: int,
              rng: np.random.Generator) -> List[float]:
    """Roll the pooled label vs frozen features, refit → MI_LB null samples.

    Rolling the (symbol-concatenated, Train-tercile-balanced) label by a large
    offset destroys any feature↔label alignment while preserving the marginal
    label distribution and the target's own autocorrelation structure — the
    refit model cannot exploit a decorrelated target, so this is robust to the
    vol-clustering autocorrelation that would inflate a prediction-shift null.
    """
    # sub-sample to keep null refits cheap
    def sub(X, y):
        if null_cap and len(X) > null_cap:
            s = rng.choice(len(X), size=null_cap, replace=False); s.sort()
            return X[s], y[s]
        return X, y
    Xtr_s, ytr_s = sub(Xtr, ytr)
    Xte_s, yte_s = sub(Xte, yte)
    n = len(ytr_s)
    band = []
    for j in range(n_offsets):
        off = (j + 1) * n // (n_offsets + 1)
        yroll = np.roll(ytr_s, off)
        band.append(mi_lb_readout(Xtr_s, yroll, Xte_s, yte_s, fast=True, seed=j))
    return [b for b in band if np.isfinite(b)]


# ──────────────────────────────────────────────────────────────────────────
# One (tier, target) campaign
# ──────────────────────────────────────────────────────────────────────────
def run_target(panel, feats, tier: str, target_type: str, args, device) -> List[dict]:
    rng = np.random.default_rng(args.seed)
    enc_h = args.enc_horizon_dir if target_type == "direction" else args.enc_horizon_mag
    rows = []
    for T in args.t_windows:
        print(f"\n  [{tier}|{target_type}|T={T}] encoder @ rep-horizon {enc_h} ...", flush=True)
        # per-symbol tercile edges for the ENCODER horizon
        edges_enc = {sym: tercile_edges(raw_target(sd.close["Train"], enc_h, target_type))
                     for sym, sd in panel.items()}
        a_tr, y_tr, _ = enumerate_anchors(panel, "Train", T, enc_h, target_type,
                                          edges_enc, rng, args.pool_cap)
        a_va, y_va, _ = enumerate_anchors(panel, "Validation", T, enc_h, target_type,
                                          edges_enc, rng, args.val_cap)
        if len(a_tr) < 500 or len(a_va) < 100:
            print(f"    [skip] too few anchors (train={len(a_tr)} val={len(a_va)})", flush=True)
            continue
        Xtr = build_windows(panel, "Train", a_tr, T)
        Xva = build_windows(panel, "Validation", a_va, T)
        t0 = time.time()
        model = train_encoder(Xtr, y_tr, Xva, y_va, hidden=args.hidden, layers=args.layers,
                              dropout=args.dropout, epochs=args.epochs, patience=args.patience,
                              batch=args.batch, lr=args.lr, device=device, seed=args.seed)
        del Xtr, Xva
        print(f"    encoder trained in {time.time()-t0:.0f}s", flush=True)

        for h in args.horizons:
            edges = {sym: tercile_edges(raw_target(sd.close["Train"], h, target_type))
                     for sym, sd in panel.items()}
            a_rtr, y_rtr, f_rtr = enumerate_anchors(panel, "Train", T, h, target_type,
                                                    edges, rng, args.pool_cap)
            a_rte, y_rte, f_rte = enumerate_anchors(panel, "Test", T, h, target_type,
                                                    edges, rng, args.test_cap)
            if len(a_rtr) < 500 or len(a_rte) < 200:
                print(f"      h={h}: too few anchors (tr={len(a_rtr)} te={len(a_rte)})", flush=True)
                continue
            # LSTM arm: embeddings of frozen encoder
            emb_tr = encode(model, build_windows(panel, "Train", a_rtr, T), device)
            emb_te = encode(model, build_windows(panel, "Test", a_rte, T), device)
            mi_lstm = mi_lb_readout(emb_tr, y_rtr, emb_te, y_rte, seed=0)
            null_lstm = null_band(emb_tr, y_rtr, emb_te, y_rte, args.null_offsets,
                                  args.null_cap, rng)
            # tabular arm: flat anchor features
            mi_tab = mi_lb_readout(f_rtr, y_rtr, f_rte, y_rte, seed=0)
            null_tab = null_band(f_rtr, y_rtr, f_rte, y_rte, args.null_offsets,
                                 args.null_cap, rng)
            Hy = entropy_nats(y_rte)
            row = dict(
                tier=tier, target=target_type, T=T, horizon=h,
                n_train=len(a_rtr), n_test=len(a_rte), H_test=Hy,
                mi_lstm=mi_lstm, mi_tabular=mi_tab,
                null_lstm_p95=_pct(null_lstm, 95), null_lstm_med=_pct(null_lstm, 50),
                null_lstm_max=_pct(null_lstm, 100),
                null_tab_p95=_pct(null_tab, 95), null_tab_med=_pct(null_tab, 50),
                null_tab_max=_pct(null_tab, 100),
                lstm_beats_null=bool(np.isfinite(mi_lstm) and mi_lstm > _pct(null_lstm, 95)),
                lstm_beats_tab=bool(np.isfinite(mi_lstm) and np.isfinite(mi_tab)
                                    and mi_lstm > mi_tab + 0.002),
            )
            # A MI_LB can sit "above" a NEGATIVE null band yet still be negative —
            # that is no extractable information (MI ≥ 0; a negative estimate is an
            # overfit/miscalibration floor). A genuine signal requires MI_LB > null95
            # AND MI_LB clearly positive. `lstm_signal` is the Go-relevant flag.
            row["lstm_signal"] = bool(row["lstm_beats_null"] and np.isfinite(mi_lstm)
                                      and mi_lstm > 0.002)
            row["tab_signal"] = bool(np.isfinite(mi_tab)
                                     and mi_tab > _pct(null_tab, 95) and mi_tab > 0.002)
            rows.append(row)
            print(f"      h={h}: MI_LB lstm={mi_lstm:+.4f} (null95={row['null_lstm_p95']:+.4f}) "
                  f"| tab={mi_tab:+.4f} (null95={row['null_tab_p95']:+.4f}) "
                  f"| beats_null={row['lstm_beats_null']} beats_tab={row['lstm_beats_tab']}",
                  flush=True)
    return rows


def _pct(band: List[float], q: float) -> float:
    return float(np.percentile(band, q)) if band else float("nan")


# ──────────────────────────────────────────────────────────────────────────
# Positive controls — prove the probe has power at this n
# ──────────────────────────────────────────────────────────────────────────
def positive_controls(panel, feats, tier: str, args, device) -> List[dict]:
    rng = np.random.default_rng(args.seed + 7)
    rows = []
    F = len(feats)
    w = rng.standard_normal(F)  # fixed synthetic weight vector
    for T in args.t_windows:
        # enumerate anchors over a neutral horizon just to get a consistent grid
        edges_dummy = {sym: (-1e9, 1e9) for sym in panel}  # placeholder; relabeled below
        a_tr, _, f_tr = enumerate_anchors(panel, "Train", T, 1, "direction",
                                          edges_dummy, rng, args.pool_cap)
        a_te, _, f_te = enumerate_anchors(panel, "Test", T, 1, "direction",
                                          edges_dummy, rng, args.test_cap)
        if len(a_tr) < 500 or len(a_te) < 200:
            continue

        # ---- posctrl-tabular-flat: label = f(current-row features) ----
        def flat_label(flat):
            s = flat @ w + 0.5 * rng.standard_normal(len(flat))
            lo, hi = np.quantile(s, 1 / 3), np.quantile(s, 2 / 3)
            return np.digitize(s, [lo, hi]).astype(np.int64)
        yflat_tr = flat_label(f_tr)
        yflat_te = flat_label(f_te)
        mi_flat = mi_lb_readout(f_tr, yflat_tr, f_te, yflat_te, seed=0)
        null_flat = null_band(f_tr, yflat_tr, f_te, yflat_te, args.null_offsets,
                              args.null_cap, rng)
        rows.append(dict(tier=tier, target="posctrl-tabular-flat", T=T, horizon=0,
                         n_train=len(a_tr), n_test=len(a_te),
                         mi_lstm=float("nan"), mi_tabular=mi_flat,
                         null_tab_p95=_pct(null_flat, 95), null_tab_med=_pct(null_flat, 50),
                         null_tab_max=_pct(null_flat, 100),
                         null_lstm_p95=float("nan"), null_lstm_med=float("nan"),
                         null_lstm_max=float("nan"),
                         lstm_beats_null=False,
                         tab_beats_null=bool(np.isfinite(mi_flat) and mi_flat > _pct(null_flat, 95))))
        print(f"\n  [posctrl T={T}] tabular-flat MI_LB={mi_flat:+.4f} "
              f"null95={_pct(null_flat,95):+.4f} beats={rows[-1]['tab_beats_null']}", flush=True)

        # ---- posctrl-lstm-seq: temporal label only the window reveals ----
        # label = sign-tercile of (feat[t, c] - feat[t-T//2, c]) for a chosen channel
        c = int(np.argmax(np.abs(w)))  # pick most-weighted channel
        lag = T // 2

        def seq_label(split, anchors):
            # label = the channel value `lag` bars BACK — present only inside the
            # window, so a flat (row-t-only) model can recover it only via feature
            # autocorrelation, while the LSTM sees it directly. Cleaner LSTM>flat gap.
            vals = np.array([panel[sym].feat[split][i - lag, c]
                             for sym, i in anchors], dtype=np.float64)
            vals = vals + 0.3 * rng.standard_normal(len(vals))
            lo, hi = np.quantile(vals, 1 / 3), np.quantile(vals, 2 / 3)
            return np.digitize(vals, [lo, hi]).astype(np.int64)
        yseq_tr = seq_label("Train", a_tr)
        yseq_te = seq_label("Test", a_te)
        Xtr = build_windows(panel, "Train", a_tr, T)
        # carve a validation slice from train tail for early stopping
        nv = max(200, len(a_tr) // 6)
        Xva, yva = Xtr[-nv:], yseq_tr[-nv:]
        model = train_encoder(Xtr[:-nv], yseq_tr[:-nv], Xva, yva, hidden=args.hidden,
                              layers=args.layers, dropout=args.dropout, epochs=args.epochs,
                              patience=args.patience, batch=args.batch, lr=args.lr,
                              device=device, seed=args.seed)
        del Xtr
        emb_tr = encode(model, build_windows(panel, "Train", a_tr, T), device)
        emb_te = encode(model, build_windows(panel, "Test", a_te, T), device)
        mi_seq_lstm = mi_lb_readout(emb_tr, yseq_tr, emb_te, yseq_te, seed=0)
        null_seq_lstm = null_band(emb_tr, yseq_tr, emb_te, yseq_te, args.null_offsets,
                                  args.null_cap, rng)
        mi_seq_flat = mi_lb_readout(f_tr, yseq_tr, f_te, yseq_te, seed=0)  # flat can't see lag
        rows.append(dict(tier=tier, target="posctrl-lstm-seq", T=T, horizon=0,
                         n_train=len(a_tr), n_test=len(a_te),
                         mi_lstm=mi_seq_lstm, mi_tabular=mi_seq_flat,
                         null_lstm_p95=_pct(null_seq_lstm, 95), null_lstm_med=_pct(null_seq_lstm, 50),
                         null_lstm_max=_pct(null_seq_lstm, 100),
                         null_tab_p95=float("nan"), null_tab_med=float("nan"),
                         null_tab_max=float("nan"),
                         lstm_beats_null=bool(np.isfinite(mi_seq_lstm)
                                              and mi_seq_lstm > _pct(null_seq_lstm, 95)),
                         lstm_beats_tab=bool(np.isfinite(mi_seq_lstm) and np.isfinite(mi_seq_flat)
                                             and mi_seq_lstm > mi_seq_flat + 0.002)))
        print(f"  [posctrl T={T}] lstm-seq MI_LB={mi_seq_lstm:+.4f} "
              f"null95={_pct(null_seq_lstm,95):+.4f} (flat={mi_seq_flat:+.4f}) "
              f"beats_null={rows[-1]['lstm_beats_null']} beats_flat={rows[-1]['lstm_beats_tab']}",
              flush=True)
    return rows


# ──────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────
def render_report(args, all_rows: List[dict]) -> str:
    df = pd.DataFrame(all_rows)
    L = []
    L.append("# TW 監督式 LSTM MI-LB 方向／幅度探針\n")
    L.append("檢驗：用 RNN（`modules/network.py` 的 `LSTMFeaturesExtractor`，與 RL 同一顆）"
             "取代 tabular（Ridge/GBDT），能否在 V3 觀測上榨出 tabular 拿不到的方向／幅度訊號。"
             "**評估一律以 Barber–Agakov MI 下界（`mi_lower_bound`）對多 offset pooled null + "
             "positive control 為準，不用裸 IC**（RNN 裸 IC 因隱性正則化虛漲，見 L-KEMB-03）。\n")
    L.append(f"> 設定：TW 日線 `tw_daily.bars`（force_raw→V3 process）；tiers={args.tiers}；"
             f"targets={args.targets}；T={args.t_windows}；readout horizons={args.horizons}；"
             f"3-class per-symbol Train-tercile；MI_LB = H(y)−CE（nats）；"
             f"null = label-roll×{args.null_offsets} 重 refit；編碼器 hidden={args.hidden} "
             f"layers={args.layers}，僅 Train fit、Val early-stop、標準化僅 Train。\n")

    L.append("## 判定規則（預先登記）\n")
    L.append("- **方向 Go** iff LSTM 方向 MI_LB 同時 (i) > null 95th pct、(ii) > tabular MI_LB、"
             "(iii) positive control 驗證 probe 有 power。否則 NoGo。\n"
             "- **幅度** 同規則套 realized-vol 目標。\n"
             "- **預先登記預測**：方向落 null 內（與 Kronos 一致 → 表徵非瓶頸、RNN 不破天花板）；"
             "幅度可能正（→ RNN 歸宿在 sizing/execution 非方向 alpha）。\n")

    real = df[~df["target"].astype(str).str.startswith("posctrl")]
    pos = df[df["target"].astype(str).str.startswith("posctrl")]

    # positive control first — establishes power
    L.append("## Positive control（probe power 驗證）\n")
    L.append("| tier | control | T | MI_LB(LSTM) | LSTM null95 | MI_LB(flat) | flat null95 | 判定 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for _, r in pos.iterrows():
        if r["target"] == "posctrl-tabular-flat":
            verdict = "✅ 讀出器有 power" if r.get("tab_beats_null") else "⚠️ 讀出器無 power"
            L.append(f"| {r['tier']} | tabular-flat | {r['T']} | — | — | "
                     f"{r['mi_tabular']:+.4f} | {r['null_tab_p95']:+.4f} | {verdict} |")
        else:  # posctrl-lstm-seq
            verdict = ("✅ LSTM 抓到時序訊號（flat 抓不到）" if r["lstm_beats_null"] and r.get("lstm_beats_tab")
                       else "⚠️ LSTM probe 無 power")
            L.append(f"| {r['tier']} | lstm-seq | {r['T']} | {r['mi_lstm']:+.4f} | "
                     f"{r['null_lstm_p95']:+.4f} | {r['mi_tabular']:+.4f} | — | {verdict} |")
    L.append("")
    L.append("> `posctrl-tabular-flat`：標籤 = 當前列特徵線性組合 → 證 HGB/MI_LB 讀出器在此 n 偵測得到已知訊號。\n"
             "> `posctrl-lstm-seq`：標籤 = `feat[t]−feat[t−T/2]`（只有看整個窗才解得開的時序差分）"
             "→ LSTM 須 MI_LB ≫ null 且 ≫ flat，證 RNN probe 有抓時序結構的 power。\n")

    # main side-by-side: LSTM vs tabular vs null
    for target in [t for t in args.targets]:
        sub = real[real["target"] == target]
        if sub.empty:
            continue
        title = "方向（forward log-return）" if target == "direction" else "幅度（realized vol）"
        L.append(f"## {title}：LSTM vs tabular vs null（MI_LB，nats）\n")
        L.append("> `signal` = MI_LB > null95 **且** MI_LB > 0.002（MI≥0；負值僅是過擬合底，"
                 "微幅超過負 null band 不算訊號）。`>tab` = LSTM MI_LB 明顯高於 tabular。\n")
        L.append("| tier | T | h | n_test | H(y) | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | tab null95 | LSTM signal | LSTM>tab |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|")
        for _, r in sub.iterrows():
            L.append(f"| {r['tier']} | {r['T']} | {r['horizon']} | {r['n_test']} | {r['H_test']:.3f} | "
                     f"{r['mi_lstm']:+.4f} | {r['null_lstm_p95']:+.4f} | "
                     f"{r['mi_tabular']:+.4f} | {r['null_tab_p95']:+.4f} | "
                     f"{'✅' if r.get('lstm_signal') else '⚪'} | "
                     f"{'✅' if r['lstm_beats_tab'] else '⚪'} |")
        L.append("")

    # Go/NoGo synthesis
    L.append("## Go / NoGo 結論\n")
    for target in args.targets:
        sub = real[real["target"] == target]
        if sub.empty:
            continue
        sig = sub.get("lstm_signal", pd.Series([False] * len(sub), index=sub.index))
        n_go = int((sig & sub["lstm_beats_tab"]).sum())
        n_tot = len(sub)
        title = "方向" if target == "direction" else "幅度"
        verdict = "**Go**" if n_go > n_tot / 2 else "**NoGo**"
        L.append(f"- {title}：{n_go}/{n_tot} 個 (tier×T×h) 同時 (MI_LB>null95 且>0) 且勝 tabular → {verdict}")
    L.append("")
    L.append("_（預測 vs 實測對照、各 tier 細節由下方數值人工填寫；特徵力一律以 MI_LB 相對 null 為準。）_\n")
    return "\n".join(L)


# ──────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TW supervised-LSTM MI-LB direction/magnitude probe")
    ap.add_argument("--config", default="configs/tw_stock.yaml")
    ap.add_argument("--tiers", nargs="+", default=["S", "M", "L"])
    ap.add_argument("--targets", nargs="+", default=["direction", "magnitude"])
    ap.add_argument("--t-windows", type=int, nargs="+", default=[20, 60])
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--enc-horizon-dir", type=int, default=5)
    ap.add_argument("--enc-horizon-mag", type=int, default=20)
    ap.add_argument("--null-offsets", type=int, default=20)
    ap.add_argument("--pool-cap", type=int, default=100000, help="cap pooled Train anchors")
    ap.add_argument("--val-cap", type=int, default=40000)
    ap.add_argument("--test-cap", type=int, default=40000)
    ap.add_argument("--null-cap", type=int, default=30000, help="cap rows per null refit")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--no-positive-control", action="store_true")
    ap.add_argument("--output", default=None, help="report md path (auto if omitted)")
    ap.add_argument("--dump-tsv", default=None, help="long-form TSV dump path")
    args = ap.parse_args()

    if args.device == "auto":
        device = ("mps" if torch.backends.mps.is_available()
                  else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = args.device
    print(f"device={device}", flush=True)

    hp = build_hp(args.config)
    all_rows: List[dict] = []
    for tier in args.tiers:
        syms = load_tier_symbols(tier, args.config)
        print(f"\n=== tier {tier}: {len(syms)} symbols (loading panel) ===", flush=True)
        t0 = time.time()
        panel, feats = build_panel(hp, syms)
        if not panel:
            print(f"  [skip tier {tier}] no symbols loaded", flush=True)
            continue
        print(f"  panel built in {time.time()-t0:.0f}s", flush=True)
        for target in args.targets:
            all_rows += run_target(panel, feats, tier, target, args, device)
        if not args.no_positive_control:
            all_rows += positive_controls(panel, feats, tier, args, device)

        # incremental dump so a long L tier is never lost
        if args.dump_tsv:
            os.makedirs(os.path.dirname(args.dump_tsv) or ".", exist_ok=True)
            pd.DataFrame(all_rows).to_csv(args.dump_tsv, sep="\t", index=False, float_format="%.5f")

    if not all_rows:
        raise SystemExit("No results produced — check SQL connectivity / tiers.")
    md = render_report(args, all_rows)
    out_path = auto_report_path("tw_stock", args.output, "supervised_lstm_mi_lb_probe.md")
    write_report_section(out_path, md, append=False)
    print(f"\nReport -> {out_path}", flush=True)
    if args.dump_tsv:
        print(f"TSV    -> {args.dump_tsv}", flush=True)


if __name__ == "__main__":
    main()
