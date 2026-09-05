"""Phase 1 — frozen-pretrained-encoder probe on the daily crypto pool (ssl_pretrain_probe).

Same readout, folds, null and labels as tools/xasset_daily/probe_three_arm.py (imported, not copied):
  panel 7d / shift 1, labels r5 / cs5 / pool5 (+ posctrl P1_flat / P2_xasset_time), WF K=3 expanding, purge 5,
  HGB with 85/15 chronological temperature calibration, label-roll refit null (20 offsets, p95).
Arms:
  A, Aplus : xasset tabular arms re-run in the same folds/seeds (reference; Go condition (iii) uses A+)
  S1/S2/S3 : encoder pretrained per fold on the 4h corpus cut at the fold's train end (pretrain.py), frozen;
             embedding of the last T 4h bars whose close <= D+1 00:00 UTC (+ asset one-hot) → HGB
  C        : same encoder / same input, from-scratch supervised on r5 fold-train terciles (patience 12), frozen
  (--finetune, Phase 2 only: encoder initialised from the S* checkpoint, fine-tuned on r5 at lr 1e-4, frozen)
pool5 uses the mean crypto embedding per day. Economic ceiling columns are informational only.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "xasset_daily")); sys.path.insert(0, str(ROOT / "tools" / "ssl_pretrain"))
from build_panel import load_panel, CRYPTO, PRICE_FEATS, DEV_END
from probe_three_arm import (readout, null_band, econ, wf_folds, tercile, build_A, build_Aplus, std_fit, posctrl_labels)
import pretrain as PT

OUTD = ROOT / "autoresearch" / "ssl_pretrain_probe"; NC = len(CRYPTO); D = PT.D


def corpus_index(C):
    """(sym_id_in_corpus, tclose) → row index, for the 9 pool coins."""
    names = list(C["symbols"]); sid = C["sid"]; tc = C["tclose"]; look = {}
    for a, s in enumerate(CRYPTO):
        if s not in names: continue
        k = names.index(s); rows = np.where(sid == k)[0]
        look[a] = dict(zip(tc[rows].tolist(), rows.tolist()))
    return look


def day_ends(C, look, days, T):
    """ends[d, a] = corpus row of the last 4h bar with close == day d + 1 (00:00 UTC), or -1 if unavailable."""
    E = np.full((len(days), NC), -1, np.int64); off = C["offsets"]; sid = C["sid"]
    dec = ((days + pd.Timedelta(days=1)).astype("int64") // 10**9).values
    for a, lk in look.items():
        for i, t in enumerate(dec):
            e = lk.get(int(t), -1)
            if e >= 0 and e - T + 1 >= off[sid[e]]: E[i, a] = e
    return E


def train_scratch(net_ctx, C, E, tr_days, yfull, T, seed, epochs=60, patience=12, lr=2e-3, init_state=None, log=print):
    """Supervised (CE on fold-train terciles) training of the encoder on the 9 pool coins' 4h windows.
    init_state None = from scratch (arm C); otherwise fine-tune from a pretrained checkpoint (Phase 2)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = net_ctx["dev"]; Zt = net_ctx["Zt"]; net = PT.build_net(Zt.shape[1], T, dev)
    if init_state is not None: net.load_state_dict(init_state)
    rows = [(d, a) for d in tr_days for a in range(NC) if E[d, a] >= 0 and yfull[d, a] >= 0]
    rows = np.array(rows); cut = int(len(rows) * 0.85); tr_in, va_in = rows[:cut], rows[cut:]
    ends = torch.as_tensor(E, device=dev); Y = torch.as_tensor(yfull, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    def loss_on(r):
        r = torch.as_tensor(r, device=dev); e = ends[r[:, 0], r[:, 1]]
        _, z = net(PT.gather(Zt, e, T)); return nn.functional.cross_entropy(net.cls(z), Y[r[:, 0], r[:, 1]])
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr_in))
        for b in range(0, len(perm), 64):
            opt.zero_grad(); l = loss_on(tr_in[perm[b:b + 64]]); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): vl = float(loss_on(va_in))
        if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval(); log(f"    scratch/ft val CE {best:.4f} ({ep+1} ep, n_train {len(tr_in)})")
    def embed(e_np):
        out = []
        with torch.no_grad():
            for b in range(0, len(e_np), 1024): out.append(net(PT.gather(Zt, e_np[b:b + 1024], T))[1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, D), np.float32)
    return embed, dict(best_val_ce=best, epochs=ep + 1, n_train=int(len(tr_in)))


def embed_days(embed, E, days_sel):
    """→ Emb (n_days, NC, D) with NaN where the window is unavailable."""
    out = np.full((E.shape[0], NC, D), np.nan, np.float32)
    dd, aa = np.where(E[days_sel] >= 0); dd = days_sel[dd]
    if len(dd): out[dd, aa] = embed(E[dd, aa])
    return out


def run(a):
    t0 = time.time(); rng = np.random.default_rng(0); log = lambda s: print(s, flush=True)
    P = load_panel("7d", 1); days = P["days"]; n = len(days); dev_idx = np.where(days <= DEV_END)[0]; nd = len(dev_idx)
    C = PT.load_corpus(a.corpus); look = corpus_index(C); E = day_ends(C, look, days, a.T)
    log(f"panel days {n} dev {nd}; corpus windows available for pool coins: {(E[dev_idx] >= 0).mean():.3f}")
    raw1 = np.diff(np.log(P["close"]), axis=0, prepend=np.nan); fund1 = P["fund"]
    targets = {k: P[k] for k in ("r5", "cs5")}; pools = {"pool5": P["pool5"]}
    if a.posctrl: targets.update(posctrl_labels(P, 20, rng))
    if a.only_labels: targets = {k: v for k, v in targets.items() if k in a.only_labels}; pools = {k: v for k, v in pools.items() if k in a.only_labels}
    rows, enc_info = [], {}
    for k, (tr_d, va_d) in enumerate(wf_folds(nd, a.K, 5)):
        if a.folds and k not in a.folds: continue
        tr_days, va_days = dev_idx[tr_d], dev_idx[va_d]
        cut_ts = int((days[tr_days[-1]] + pd.Timedelta(days=1)).timestamp())          # decision point of the last train day
        log(f"[fold{k}] train {days[tr_days[0]].date()}→{days[tr_days[-1]].date()} valid {days[va_days[0]].date()}→{days[va_days[-1]].date()} cut={pd.Timestamp(cut_ts, unit='s', tz='UTC')}")
        di_tr, ai_tr, A_tr = build_A(P, tr_days); di_va, ai_va, A_va = build_A(P, va_days)
        feats, Embs = {}, {}
        if "A" in a.arms: feats["A"] = (A_tr, A_va)
        if "Aplus" in a.arms: feats["Aplus"] = (build_Aplus(P, di_tr, ai_tr), build_Aplus(P, di_va, ai_va))
        feats = {k2: (std_fit(np.concatenate([x, y]), np.arange(len(x)))[0][:len(x)], std_fit(np.concatenate([x, y]), np.arange(len(x)))[0][len(x):]) for k2, (x, y) in feats.items()}
        # supervised labels (r5 fold-train terciles) for arm C / fine-tune
        yfull = np.full((n, NC), -1, int)
        for asset in range(NC): yfull[:, asset] = tercile(P["r5"][tr_days, asset], P["r5"][:, asset])
        yfull[~np.isin(np.arange(n), tr_days)] = -1
        ctx = None
        for arm in [x for x in a.arms if x in ("S1", "S2", "S3", "C")]:
            if arm == "C":
                if ctx is None:                                   # same fold-cut standardisation as the S* arms
                    import torch; Zn, _ = PT.standardise(C, cut_ts); dev = "mps" if torch.backends.mps.is_available() else "cpu"
                    ctx = dict(Zt=torch.tensor(Zn, device=dev), dev=dev)
                embed, info = train_scratch(ctx, C, E, tr_days, yfull, a.T, seed=k, log=log)
            else:
                embed, info, ctx = PT.pretrain(arm, cut_ts, C=C, T=a.T, seed=k, epochs=a.pt_epochs, tag=a.pt_tag, log=log)
                if a.finetune:
                    st = {kk: v.clone() for kk, v in ctx["net"].state_dict().items()}
                    embed, ft = train_scratch(ctx, C, E, tr_days, yfull, a.T, seed=k, lr=1e-4, init_state=st, log=log); info = dict(info, finetune=ft)
            enc_info[f"{arm}_f{k}"] = info; log(f"[fold{k}] {arm} {json.dumps({kk: v for kk, v in info.items() if kk != 'val_hist'}, default=str)}")
            Emb = embed_days(embed, E, np.concatenate([tr_days, va_days])); Embs[arm] = Emb
            feats[arm] = (np.concatenate([Emb[di_tr, ai_tr], np.eye(NC)[ai_tr]], 1), np.concatenate([Emb[di_va, ai_va], np.eye(NC)[ai_va]], 1))
        for lab, tg in targets.items():
            ytr = np.full(len(di_tr), -1, int); yva = np.full(len(di_va), -1, int)
            for asset in range(NC):
                mtr, mva = ai_tr == asset, ai_va == asset
                ytr[mtr] = tercile(tg[tr_days, asset], tg[di_tr[mtr], asset]); yva[mva] = tercile(tg[tr_days, asset], tg[di_va[mva], asset])
            for arm, (Xtr, Xva) in feats.items():
                Xtr2, Xva2 = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                ytr2 = np.where(np.isfinite(Xtr).all(1), ytr, -1); yva2 = np.where(np.isfinite(Xva).all(1), yva, -1)   # no-window rows dropped
                v, p = readout(Xtr2, ytr2, Xva2, yva2, (0, 1, 2), seed=k)
                nb = null_band(Xtr2, ytr2, Xva2, yva2, (0, 1, 2), a.null, rng) if a.null else np.array([np.nan])
                gs, ns, tu = econ(p, di_va, ai_va, raw1, fund1) if p is not None and lab.startswith(("r", "cs")) else (np.nan, np.nan, np.nan)
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=np.nanpercentile(nb, 95), null_mean=np.nanmean(nb),
                                 n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()), gross_sharpe=gs, net_sharpe=ns, turnover=tu))
                log(f"[fold{k}] {arm:5s} {lab:15s} MI={v:+.4f} null95={rows[-1]['null_p95']:+.4f} gS={gs:+.2f} nS={ns:+.2f}")
        for lab, tg in pools.items():
            def dayX(arm, dd):
                if arm == "A": return np.nanmean(P["X"][dd, :NC, :len(PRICE_FEATS)], 1)
                if arm == "Aplus": return np.concatenate([P["X"][dd].reshape(len(dd), -1), P["fresh"][dd]], 1)
                return np.nanmean(Embs[arm][dd], 1)
            ytr = np.where(np.isfinite(tg[tr_days]), (tg[tr_days] > 0).astype(int), -1); yva = np.where(np.isfinite(tg[va_days]), (tg[va_days] > 0).astype(int), -1)
            for arm in feats:
                Xtr, Xva = dayX(arm, tr_days), dayX(arm, va_days)
                if arm in Embs:                                   # embedding arms: drop days with no window; tabular arms keep xasset nan→0
                    ytr2 = np.where(np.isfinite(Xtr).all(1), ytr, -1); yva2 = np.where(np.isfinite(Xva).all(1), yva, -1)
                else: ytr2, yva2 = ytr, yva
                Xtr, Xva = np.nan_to_num(Xtr), np.nan_to_num(Xva)
                v, p = readout(Xtr, ytr2, Xva, yva2, (0, 1), seed=k)
                nb = null_band(Xtr, ytr2, Xva, yva2, (0, 1), a.null, rng) if a.null else np.array([np.nan])
                rows.append(dict(fold=k, arm=arm, label=lab, mi_lb=v, null_p95=np.nanpercentile(nb, 95), null_mean=np.nanmean(nb), n_tr=int((ytr2 >= 0).sum()), n_va=int((yva2 >= 0).sum()), gross_sharpe=np.nan, net_sharpe=np.nan, turnover=np.nan))
                log(f"[fold{k}] {arm:5s} {lab:15s} MI={v:+.4f} null95={rows[-1]['null_p95']:+.4f}")
    df = pd.DataFrame(rows); out = OUTD / "reports" / f"p1_{a.tag}_T{a.T}"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rows.tsv", sep="\t", index=False)
    df["pass"] = (df.mi_lb > df.null_p95) & (df.mi_lb > 0.002)
    summ = df.groupby(["arm", "label"]).agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"), mi_min=("mi_lb", "min"), folds_pass=("pass", "sum"),
                                             gS_med=("gross_sharpe", "median"), nS_med=("net_sharpe", "median")).reset_index()
    if "Aplus" in set(summ.arm):
        ap = summ[summ.arm == "Aplus"].set_index("label").mi_med
        summ["d_vs_Aplus"] = summ.apply(lambda r: r.mi_med - ap.get(r.label, np.nan), axis=1)
        summ["Go"] = (summ.mi_med > summ.null95_med) & (summ.mi_med > 0.002) & (summ.d_vs_Aplus > 0.002) & (summ.folds_pass >= 2)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    json.dump(dict(args=vars(a), encoders=enc_info, minutes=(time.time() - t0) / 60), open(out / "meta.json", "w"), indent=1, default=str)
    print(summ.to_string()); print(f"done {(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "Aplus", "S1", "S2", "S3", "C"]); ap.add_argument("--T", type=int, default=PT.T_DEFAULT)
    ap.add_argument("--K", type=int, default=3); ap.add_argument("--null", type=int, default=20); ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--posctrl", action="store_true"); ap.add_argument("--only-labels", nargs="*", default=None)
    ap.add_argument("--pt-epochs", type=int, default=12); ap.add_argument("--pt-tag", default="main"); ap.add_argument("--tag", default="main")
    ap.add_argument("--corpus", default="corpus_4h.npz"); ap.add_argument("--finetune", action="store_true", help="Phase 2 only: fine-tune S* encoder on r5 before freezing")
    run(ap.parse_args())
