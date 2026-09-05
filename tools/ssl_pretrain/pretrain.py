"""Self-supervised pretraining on the 4h PIT corpus (ssl_pretrain_probe, Phase 1 arms S1 / S2 / S3).

One encoder for every objective (design.md): Transformer d=64, 2 layers, 4 heads, ff=128, pre-norm, learned
positional embedding over T bars; embedding = LayerNorm hidden state at the LAST position.
  S1 : masked feature reconstruction (25 % of bars replaced by a learned mask token; MSE on masked bars only)
  S2 : contrastive — positive = same symbol, window end shifted by δ∈[1, T/2]; negatives = other symbols in batch
       (same-symbol pairs removed from the denominator); NT-Xent τ=0.1, projection head 64→64→32
  S3 : multi-horizon return regression (aux) — future 1/6/30-bar log return / (vol30·√h), Huber
Fold discipline: every window (and every S3 target horizon end) must have bar close <= `cut`; standardisation
stats (median / MAD) are computed on rows <= cut only. 5 % of symbols are held out for early stopping.
P3 learnability control: `--corpus corpus_4h_planted.npz --eval-plant` pretrains on the planted corpus and
reads out the hidden Markov regime g at the window end from the frozen embedding (held-out symbols).
Flag-gated, standalone; nothing in the training pipeline imports this file.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DAT = ROOT / "Datas" / "external" / "ssl_pretrain"
sys.path.insert(0, str(ROOT / "tools" / "xasset_daily"))
D, LAYERS, HEADS, T_DEFAULT = 64, 2, 4, 60


def load_corpus(name="corpus_4h.npz"):
    z = np.load(DAT / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


def standardise(C, cut_ts):
    X = C["X"]; m = C["tclose"] <= cut_ts
    med = np.nanmedian(X[m], 0); mad = np.nanmedian(np.abs(X[m] - med), 0) * 1.4826 + 1e-6
    Z = np.clip((X - med) / mad, -5, 5); fin = np.isfinite(Z).astype(np.float32); Z = np.nan_to_num(Z, nan=0.0).astype(np.float32)
    return np.concatenate([Z, fin.mean(1, keepdims=True)], 1), dict(med=med, mad=mad)      # (N, F+1)


def window_ends(C, cut_ts, T, need_y3=False, hmax=30):
    """Indices e such that [e-T+1, e] lies inside one symbol and tclose[e] <= cut (S3: target end also <= cut)."""
    N = len(C["sid"]); off = C["offsets"]; sid = C["sid"]; tc = C["tclose"]
    start = off[sid]                                             # first row of each row's symbol
    ok = (np.arange(N) - T + 1 >= start) & (tc <= cut_ts)
    if need_y3:
        e2 = np.minimum(np.arange(N) + hmax, N - 1)
        ok &= np.isfinite(C["y3"]).all(1) & (sid[e2] == sid) & (tc[e2] <= cut_ts)
    return np.where(ok)[0]


def build_net(F, T, dev):
    import torch, torch.nn as nn
    class Enc(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(F, D); s.pos = nn.Embedding(T, D); s.mask_tok = nn.Parameter(torch.zeros(D))
            layer = nn.TransformerEncoderLayer(D, HEADS, 2 * D, dropout=0.1, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(layer, LAYERS); s.norm = nn.LayerNorm(D)
            s.rec = nn.Linear(D, F - 1); s.proj = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 32))
            s.reg = nn.Linear(D, 3); s.cls = nn.Linear(D, 3)
        def forward(s, x, mask=None):                            # x (B,T,F); mask (B,T) bool → replaced by mask token
            h = s.inp(x)
            if mask is not None: h = torch.where(mask[..., None], s.mask_tok.expand_as(h), h)
            h = s.enc(h + s.pos.weight[None]); h = s.norm(h)
            return h, h[:, -1]
    return Enc().to(dev)


def gather(Zt, ends, T):
    import torch
    ar = torch.arange(T, device=Zt.device)
    idx = torch.as_tensor(ends, device=Zt.device)[:, None] - (T - 1 - ar)[None]
    return Zt[idx]


def pretrain(obj, cut_ts, C=None, T=T_DEFAULT, seed=0, epochs=12, n_per_epoch=60000, batch=256, lr=1e-3,
             patience=3, tag="main", corpus="corpus_4h.npz", device=None, force=False, log=print):
    """Returns (embed_fn(ends)->(n,D) numpy, info). Cached at DAT/enc_{obj}_{tag}_T{T}_cut{cut}.pt."""
    import torch, torch.nn as nn, torch.nn.functional as Fn
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    C = C or load_corpus(corpus); Zn, stats = standardise(C, cut_ts); F = Zn.shape[1]
    Zt = torch.tensor(Zn, device=dev); net = build_net(F, T, dev)
    path = DAT / f"enc_{obj}_{tag}_T{T}_cut{int(cut_ts)}.pt"
    if path.exists() and not force:
        st = torch.load(path, map_location=dev); net.load_state_dict(st["state"]); info = st["info"]; log(f"[cache] {path.name} {info}")
    else:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        ends = window_ends(C, cut_ts, T, need_y3=(obj == "S3"))
        nsym = len(C["symbols"]); val_sym = rng.permutation(nsym)[: max(1, nsym // 20)]
        isval = np.isin(C["sid"][ends], val_sym); tr_e, va_e = ends[~isval], ends[isval]
        va_e = rng.choice(va_e, min(5000, len(va_e)), replace=False); sid_t = torch.as_tensor(C["sid"].astype(np.int64), device=dev)
        y3 = torch.tensor(np.nan_to_num(np.clip(C["y3"], -5, 5)), device=dev)
        start = torch.as_tensor(C["offsets"][C["sid"]], device=dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)

        def loss_on(e_np, train):
            e = torch.as_tensor(e_np, device=dev); x = gather(Zt, e, T)
            if obj == "S1":
                m = torch.rand(x.shape[:2], device=dev) < 0.25
                h, _ = net(x, m); rec = net.rec(h)
                return ((rec - x[..., :-1]) ** 2)[m].mean()
            if obj == "S2":
                delta = torch.randint(1, T // 2 + 1, (len(e),), device=dev)
                e2 = torch.maximum(e - delta, start[e] + T - 1)
                _, za = net(x); _, zb = net(gather(Zt, e2, T))
                za = Fn.normalize(net.proj(za), dim=1); zb = Fn.normalize(net.proj(zb), dim=1)
                logits = za @ zb.t() / 0.1
                same = sid_t[e][:, None] == sid_t[e][None, :]; same.fill_diagonal_(False)
                logits = logits.masked_fill(same, -1e9); tgt = torch.arange(len(e), device=dev)
                return 0.5 * (Fn.cross_entropy(logits, tgt) + Fn.cross_entropy(logits.t(), tgt))
            if obj == "S3":
                _, z = net(x); return Fn.huber_loss(net.reg(z), y3[e])
            raise ValueError(obj)

        best, bad, state, hist = 1e9, 0, None, []
        for ep in range(epochs):
            net.train(); perm = rng.choice(tr_e, min(n_per_epoch, len(tr_e)), replace=False); t0 = time.time()
            for b in range(0, len(perm), batch):
                opt.zero_grad(); l = loss_on(perm[b:b + batch], True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval(); vl = []
            with torch.no_grad():
                for b in range(0, len(va_e), 512): vl.append(float(loss_on(va_e[b:b + 512], False)))
            vl = float(np.mean(vl)); hist.append(vl); log(f"  [{obj} ep{ep}] val={vl:.4f} ({time.time()-t0:.0f}s)")
            if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
        net.load_state_dict(state)
        info = dict(obj=obj, best_val=best, epochs=ep + 1, n_train_windows=int(len(tr_e)), n_symbols=int(nsym), val_hist=hist, cut=int(cut_ts), T=T, seed=seed)
        torch.save(dict(state=state, info=info), path)
    net.eval()
    def embed(ends):
        out = []
        with torch.no_grad():
            for b in range(0, len(ends), 1024): out.append(net(gather(Zt, ends[b:b + 1024], T))[1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, D), np.float32)
    return embed, info, dict(net=net, Zt=Zt, stats=stats, dev=dev)


def eval_plant(a):
    """P3: pretrain on planted corpus, read out hidden regime g (3-class) at window end on held-out symbols."""
    from probe_three_arm import readout, null_band
    C = load_corpus(a.corpus); g = C["g"]; cut = int(C["tclose"].max()); rng = np.random.default_rng(0)
    rows = []
    for obj in a.objs:
        embed, info, _ = pretrain(obj, cut, C=C, T=a.T, seed=0, epochs=a.epochs, tag=a.tag, corpus=a.corpus)
        ends = window_ends(C, cut, a.T); nsym = len(C["symbols"])
        hold = np.isin(C["sid"][ends], np.random.default_rng(0).permutation(nsym)[: nsym // 20])   # same 5 % symbols as pretrain val
        tr = rng.choice(ends[~hold], 20000, replace=False); te = rng.choice(ends[hold], min(5000, hold.sum()), replace=False)
        tr, te = np.sort(tr), np.sort(te)
        Xtr, Xte = embed(tr), embed(te); ytr, yte = g[tr].astype(int), g[te].astype(int)
        v, _ = readout(Xtr, ytr, Xte, yte, (0, 1, 2)); nb = null_band(Xtr, ytr, Xte, yte, (0, 1, 2), a.null, rng)
        rows.append(dict(obj=obj, mi_lb=v, null_p95=float(np.nanpercentile(nb, 95)), **{k: info[k] for k in ("best_val", "epochs", "n_train_windows")}))
        print(f"[P3] {obj}: MI={v:+.4f} null95={rows[-1]['null_p95']:+.4f} info={info['best_val']:.4f}/{info['epochs']}ep", flush=True)
    import pandas as pd; df = pd.DataFrame(rows); out = ROOT / "autoresearch" / "ssl_pretrain_probe" / "reports"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"p3_plant_{a.tag}.tsv", sep="\t", index=False); print(df.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objs", nargs="+", default=["S1", "S2", "S3"]); ap.add_argument("--T", type=int, default=T_DEFAULT)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--tag", default="main")
    ap.add_argument("--corpus", default="corpus_4h.npz"); ap.add_argument("--cut", default=None, help="UTC timestamp; default = corpus cut")
    ap.add_argument("--eval-plant", action="store_true"); ap.add_argument("--null", type=int, default=20)
    a = ap.parse_args()
    if a.eval_plant: eval_plant(a)
    else:
        import pandas as pd
        C = load_corpus(a.corpus); cut = int(pd.Timestamp(a.cut, tz="UTC").timestamp()) if a.cut else int(C["tclose"].max())
        for o in a.objs: _, info, _ = pretrain(o, cut, C=C, T=a.T, epochs=a.epochs, tag=a.tag, corpus=a.corpus); print(json.dumps(info, default=str))
