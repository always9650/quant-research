"""Phase 1 — three-arm same-readout MI-LB probe (A / A+ / C) on the daily token panel.

Arms (design.md §Phase 1):
  A  : own 14 per-bar features + asset one-hot                       → HGB
  A+ : A + all 19 tokens' features flattened + fresh masks           → HGB   (tabular equivalent of attention)
  C  : 19 tokens × T days → small Transformer, supervised on r5, frozen; crypto-token embedding → same HGB
Labels: r{h} / cs{h} / net{h} (per-asset fold-train terciles, 3-class), pool{h} (day-level sign, 2-class).
Null : label-roll refit (20 offsets) per (arm, label, h, fold). Positive controls P1 (tabular-flat) and P2
       (cross-asset × cross-time interaction, solvable only by a sequence model).
Economic ceiling (informational only): signal = P(up)−P(down) → weights ∝ signal (Σ|w|=1), daily rebalance,
gross / taker-5bps net Sharpe on the valid fold (365 bars/yr; funding deducted in net).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel import load_panel, CRYPTO, PRICE_FEATS, ROOT, DEV_END

OUTD = ROOT / "autoresearch" / "xasset_daily_attention"
NC = len(CRYPTO)

# ───────────────────────── helpers ─────────────────────────
def entropy(y):
    _, c = np.unique(y, return_counts=True); p = c / c.sum(); return float(-(p * np.log(p)).sum())

def mi_lb(y, p, classes):
    p = np.clip(p, 1e-9, None); p = p / p.sum(1, keepdims=True)
    return entropy(y) - float(log_loss(y, p, labels=list(classes)))

def hgb(seed=0, fast=False):
    return HistGradientBoostingClassifier(max_iter=60 if fast else 150, learning_rate=0.06, max_leaf_nodes=15,
                                          l2_regularization=1.0, min_samples_leaf=60, random_state=seed)

def wf_folds(n, K, purge):
    edges = np.linspace(0, n, K + 2, dtype=int)
    return [(np.arange(0, max(edges[k] - purge, 1)), np.arange(edges[k], edges[k + 1])) for k in range(1, K + 1)]

def tercile(train_vals, vals):
    q = np.nanquantile(train_vals, [1 / 3, 2 / 3])
    out = np.full(vals.shape, -1, int); ok = np.isfinite(vals)
    out[ok] = np.digitize(vals[ok], q)   # 0/1/2
    return out

def readout(Xtr, ytr, Xte, yte, classes, seed=0, fast=False):
    """Same readout for every arm: HGB fit on the chronologically-first 85% of train rows, temperature τ fitted
    on the last 15% (calibration slice, still inside train), applied to the test fold. Removes the calibration
    tax that otherwise dominates the Barber–Agakov bound under regime shift (fold0 raw CE ≫ H(Y))."""
    m = ytr >= 0; mt = yte >= 0
    if m.sum() < 200 or mt.sum() < 80 or len(np.unique(ytr[m])) < 2: return np.nan, None
    idx = np.where(m)[0]; cut = int(len(idx) * 0.85); fit_i, cal_i = idx[:cut], idx[cut:]
    if len(np.unique(ytr[fit_i])) < 2: return np.nan, None
    clf = hgb(seed, fast).fit(Xtr[fit_i], ytr[fit_i])
    def proba(X):
        p = np.full((len(X), len(classes)), 1e-9); pp = clf.predict_proba(X)
        for j, c in enumerate(clf.classes_): p[:, list(classes).index(c)] = pp[:, j]
        return p
    lp_cal = np.log(np.clip(proba(Xtr[cal_i]), 1e-9, None)); ycal = ytr[cal_i]
    def ce_at(tau):
        z = lp_cal / tau; z -= z.max(1, keepdims=True); q = np.exp(z); q /= q.sum(1, keepdims=True)
        return float(log_loss(ycal, q, labels=list(classes))) if len(np.unique(ycal)) > 1 else 9.0
    taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25)); tau = taus[int(np.argmin([ce_at(t) for t in taus]))]
    p = np.zeros((len(Xte), len(classes))); lp = np.log(np.clip(proba(Xte[mt]), 1e-9, None)) / tau
    lp -= lp.max(1, keepdims=True); q = np.exp(lp); p[mt] = q / q.sum(1, keepdims=True)
    return mi_lb(yte[mt], p[mt], classes), p

def null_band(Xtr, ytr, Xte, yte, classes, n_off, rng):
    m = ytr >= 0; idx = np.where(m)[0]; band = []
    for j in range(n_off):
        off = (j + 1) * len(idx) // (n_off + 1)
        yr = ytr.copy(); yr[idx] = np.roll(ytr[idx], off)
        v, _ = readout(Xtr, yr, Xte, yte, classes, seed=j, fast=True)
        if np.isfinite(v): band.append(v)
    return np.array(band)

def econ(p, days_idx, asset_idx, raw1, fund1, cost=0.0005):
    """p: (rows,3) class probs for rows (day, asset). Signal s=P(up)-P(down). Daily rebalance, hold 1 day."""
    n = raw1.shape[0]
    S = np.zeros((n, NC)); S[days_idx, asset_idx] = p[:, 2] - p[:, 0]
    W = S / np.maximum(np.abs(S).sum(1, keepdims=True), 1e-9)
    ret = np.nansum(W[:-1] * np.nan_to_num(raw1[1:]), 1)                 # position at D earns bar D+1
    carry = np.nansum(W[:-1] * np.nan_to_num(fund1[1:]), 1)
    turn = np.abs(np.diff(W, axis=0)).sum(1)
    used = np.isin(np.arange(n - 1), np.unique(days_idx))
    g = ret[used]; nt = (ret - carry - cost * turn)[used]
    sh = lambda x: float(np.mean(x) / (np.std(x) + 1e-12) * np.sqrt(365))
    return sh(g), sh(nt), float(turn[used].mean())

# ───────────────────────── arm feature builders ─────────────────────────
def std_fit(X, tr_rows):
    mu = np.nanmean(X[tr_rows], axis=0); sd = np.nanstd(X[tr_rows], axis=0) + 1e-9
    return np.nan_to_num((X - mu) / sd, nan=0.0), np.isfinite(X).astype(np.float32)

def build_A(P, days_sel):
    X = P["X"][:, :NC, :len(PRICE_FEATS)]                               # (n, NC, 14)
    rows = [(d, a) for d in days_sel for a in range(NC) if np.isfinite(X[d, a]).all()]
    di = np.array([r[0] for r in rows]); ai = np.array([r[1] for r in rows])
    F = np.concatenate([X[di, ai], np.eye(NC)[ai]], 1)
    return di, ai, F

def build_Aplus(P, di, ai):
    X = P["X"]; n, T, Fd = X.shape
    flat = X.reshape(n, T * Fd)[di]; fr = P["fresh"][di]
    own = np.concatenate([X[di, ai, :len(PRICE_FEATS)], np.eye(NC)[ai]], 1)
    return np.concatenate([own, flat, fr], 1)

# ───────────────────────── arm C: token transformer ─────────────────────────
def train_transformer(P, tr_days, y_tr, T, d=64, layers=2, heads=4, epochs=40, seed=0, device=None, patience=5, lr=2e-3):
    """y_tr: (n, NC) int labels (-1 = missing) aligned to panel days. Returns embed(days)→(len, NC, d)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    X = P["X"]; n, NT, Fd = X.shape
    mu = np.nanmean(X[tr_days], axis=0); sd = np.nanstd(X[tr_days], axis=0) + 1e-9
    Z = np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)
    M = np.isfinite(X).all(-1).astype(np.float32)                        # token valid mask (n, NT)
    Zt = torch.tensor(np.concatenate([Z, M[..., None]], -1), device=dev)   # (n, NT, Fd+1)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(Fd + 1, d); s.tok = nn.Embedding(NT, d); s.pos = nn.Embedding(T, d)
            enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(enc, layers); s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, 3)
        def forward(s, idx):                                               # idx: (B,) end-day indices
            ar = torch.arange(T, device=dev); days = idx[:, None] - (T - 1 - ar)[None, :]   # (B,T)
            x = Zt[days]                                                   # (B,T,NT,Fd+1)
            B = x.shape[0]
            h = s.inp(x) + s.tok.weight[None, None] + s.pos.weight[None, :, None]
            h = s.enc(h.reshape(B, T * NT, d))
            e = s.norm(h.reshape(B, T, NT, d)[:, -1, :NC])                # last step, crypto tokens (B,NC,d)
            return e, s.head(e)
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    tr = np.array([t for t in tr_days if t >= T - 1 and (y_tr[t] >= 0).any()])
    cut = int(len(tr) * 0.85); tr_in, va_in = tr[:cut], tr[cut:]
    Y = torch.tensor(y_tr, device=dev)
    def loss_on(idx):
        _, lo = net(torch.tensor(idx, device=dev)); yy = Y[idx]; m = yy >= 0
        return nn.functional.cross_entropy(lo[m], yy[m])
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr_in)
        for b in range(0, len(perm), 64):
            opt.zero_grad(); l = loss_on(perm[b:b + 64]); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): vl = float(loss_on(va_in))
        if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    def embed(day_idx):
        out = []
        with torch.no_grad():
            for b in range(0, len(day_idx), 256):
                e, _ = net(torch.tensor(day_idx[b:b + 256], device=dev)); out.append(e.cpu().numpy())
        return np.concatenate(out)
    return embed, dict(best_val_ce=best, epochs=ep + 1, n_train_days=len(tr_in))

# ───────────────────────── positive controls ─────────────────────────
def posctrl_labels(P, T, rng):
    X = P["X"]; tok = list(P["tokens"]); n = X.shape[0]
    fi = {f: i for i, f in enumerate(PRICE_FEATS)}
    own = X[:, :NC]
    p1 = 0.6 * own[..., fi["tsmom20"]] + 0.4 * own[..., fi["rsi14"]] / 20 + rng.normal(0, 0.3, (n, NC))
    if "SPY" not in tok: return {}
    spy = X[:, tok.index("SPY"), fi["ret5"]]; vix = X[:, tok.index("COND"), 6]
    lag = np.full(n, np.nan); lag[T // 2:] = spy[:-(T // 2)]
    reg = np.sign(vix - np.nanmedian(vix))
    p2 = (lag * reg)[:, None] * np.ones((1, NC)) + rng.normal(0, 0.15 * np.nanstd(lag), (n, NC))
    return {"P1_flat": p1, "P2_xasset_time": p2}

# ───────────────────────── main ─────────────────────────
def run(a):
    t0 = time.time(); rng = np.random.default_rng(0)
    P = load_panel(a.grid, a.shift); days = P["days"]; n = len(days)
    if a.drop_macro:                       # Phase 2: remove macro + conditioning tokens (keep crypto pool only)
        P["X"] = P["X"][:, :NC].copy(); P["fresh"] = P["fresh"][:, :NC].copy(); P["tokens"] = P["tokens"][:NC]
    if a.shuffle_tokens:                   # Phase 2: destroy token identity ↔ feature correspondence for non-target tokens (per day)
        rs = np.random.default_rng(1); Xs = P["X"].copy()
        for t in range(n): Xs[t, NC:] = Xs[t, NC:][rs.permutation(Xs.shape[1] - NC)]
        P["X"] = Xs
    dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx)
    raw1 = np.diff(np.log(P["close"]), axis=0, prepend=np.nan); fund1 = P["fund"]
    targets = {f"{lab}{h}": P[f"{lab}{h}"] for h in a.hs for lab in ("r", "cs", "net")}
    pools = {f"pool{h}": P[f"pool{h}"] for h in a.hs}
    if a.posctrl: targets.update(posctrl_labels(P, a.T, rng))
    if a.only_labels: targets = {k2: v for k2, v in targets.items() if k2 in a.only_labels}; pools = {k2: v for k2, v in pools.items() if k2 in a.only_labels}
    rows, embeds = [], {}
    for k, (tr_d, va_d) in enumerate(wf_folds(nd, a.K, max(a.hs))):
        tr_days, va_days = dev_idx[tr_d], dev_idx[va_d]
        di_tr, ai_tr, A_tr = build_A(P, tr_days); di_va, ai_va, A_va = build_A(P, va_days)
        feats = {}
        if "A" in a.arms: feats["A"] = (A_tr, A_va)
        if "Aplus" in a.arms: feats["Aplus"] = (build_Aplus(P, di_tr, ai_tr), build_Aplus(P, di_va, ai_va))
        # standardise (HGB is scale-free, but keep NaN→0 + finite mask consistent)
        feats = {k2: (std_fit(np.concatenate([x, y]), np.arange(len(x)))[0][:len(x)], std_fit(np.concatenate([x, y]), np.arange(len(x)))[0][len(x):]) for k2, (x, y) in feats.items()}
        if "C" in a.arms:
            # supervise the encoder on the primary label r{h_rep} with train-fold terciles (per asset)
            rep = a.train_label or f"r{a.hs[0]}"; yfull = np.full((n, NC), -1, int)
            for asset in range(NC):
                yfull[:, asset] = tercile(targets[rep][tr_days, asset], targets[rep][:, asset])
            yfull[~np.isin(np.arange(n), tr_days)] = -1
            embed, info = train_transformer(P, tr_days, yfull, a.T, seed=k, epochs=a.epochs, patience=a.patience, lr=a.lr)
            E = np.full((n, NC, 64), np.nan, np.float32)
            ok_days = np.concatenate([tr_days[tr_days >= a.T - 1], va_days]); E[ok_days] = embed(ok_days)
            feats["C"] = (np.concatenate([E[di_tr, ai_tr], np.eye(NC)[ai_tr]], 1), np.concatenate([E[di_va, ai_va], np.eye(NC)[ai_va]], 1))
            embeds[k] = info; print(f"[fold{k}] transformer {info}", flush=True)
        for lab, tg in targets.items():
            ytr = np.full(len(di_tr), -1, int); yva = np.full(len(di_va), -1, int)
            for asset in range(NC):
                mtr, mva = ai_tr == asset, ai_va == asset
                ytr[mtr] = tercile(tg[tr_days, asset], tg[di_tr[mtr], asset]); yva[mva] = tercile(tg[tr_days, asset], tg[di_va[mva], asset])
            for arm, (Xtr, Xva) in feats.items():
                Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr2, ytr, Xva2, yva, (0, 1, 2), seed=k)
                nb = null_band(Xtr2, ytr, Xva2, yva, (0, 1, 2), a.null, rng) if a.null else np.array([np.nan])
                gs, ns, tu = econ(p, di_va, ai_va, raw1, fund1) if p is not None and lab.startswith(("r", "cs")) else (np.nan, np.nan, np.nan)
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=np.nanpercentile(nb, 95), null_mean=np.nanmean(nb),
                                 n_tr=int((ytr >= 0).sum()), n_va=int((yva >= 0).sum()), gross_sharpe=gs, net_sharpe=ns, turnover=tu))
                print(f"[fold{k}] {arm:5s} {lab:15s} MI={v:+.4f} null95={rows[-1]['null_p95']:+.4f} gS={gs:+.2f} nS={ns:+.2f}", flush=True)
        # pool-level (day rows): A = mean own feats, A+ = flattened all tokens, C = mean crypto embedding
        for lab, tg in pools.items():
            def dayX(arm, dd):
                if arm == "A": return np.nanmean(P["X"][dd, :NC, :len(PRICE_FEATS)], 1)
                if arm == "Aplus": return np.concatenate([P["X"][dd].reshape(len(dd), -1), P["fresh"][dd]], 1)
                if arm == "C": return np.nanmean(E[dd], 1)
            ytr = np.where(np.isfinite(tg[tr_days]), (tg[tr_days] > 0).astype(int), -1); yva = np.where(np.isfinite(tg[va_days]), (tg[va_days] > 0).astype(int), -1)
            for arm in feats:
                Xtr, Xva = np.nan_to_num(dayX(arm, tr_days)), np.nan_to_num(dayX(arm, va_days))
                v, p = readout(Xtr, ytr, Xva, yva, (0, 1), seed=k)
                nb = null_band(Xtr, ytr, Xva, yva, (0, 1), a.null, rng) if a.null else np.array([np.nan])
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=np.nanpercentile(nb, 95), null_mean=np.nanmean(nb), n_tr=int((ytr >= 0).sum()), n_va=int((yva >= 0).sum()), gross_sharpe=np.nan, net_sharpe=np.nan, turnover=np.nan))
                print(f"[fold{k}] {arm:5s} {lab:15s} MI={v:+.4f} null95={rows[-1]['null_p95']:+.4f}", flush=True)
    df = pd.DataFrame(rows); out = OUTD / "reports" / f"p1_{a.tag}_{a.grid}_T{a.T}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False)
    summ = df.groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"),
                                             gS_med=("gross_sharpe", "median"), nS_med=("net_sharpe", "median"), turn=("turnover", "median")).reset_index()
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), transformer=embeds, minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    print(summ.to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="7d"); ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--hs", type=int, nargs="+", default=[5, 20]); ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--K", type=int, default=3); ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--arms", nargs="+", default=["A", "Aplus", "C"]); ap.add_argument("--posctrl", action="store_true")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--tag", default="main")
    ap.add_argument("--drop-macro", action="store_true"); ap.add_argument("--shuffle-tokens", action="store_true")
    ap.add_argument("--train-label", default=None, help="supervise arm C on this target instead of r{h0} (e.g. P2_xasset_time for the architecture positive control)")
    ap.add_argument("--only-labels", nargs="*", default=None)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--lr", type=float, default=2e-3)
    run(ap.parse_args())
