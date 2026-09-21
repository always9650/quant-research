"""Study A' anti-overfit ablations of the arm-3 selector (design.md §5.10.7).

Everything here is on inner-val ONLY. `fold.test` is never read and FROZEN
never touched -- the four TEST faces were spent once in g2_meta §E and are
in-sample for every arm-3 variant from then on (design §5.7.5).

The selector under test is Phase 0 arm-3, unchanged: window label, K_label=10,
the 27 columns of g2_probe.build(), HGB(depth 3 / 200 iters / lr 0.05 /
leaf 100 / l2 1.0 / seed 0) fitted on inner-train, 4 rolling folds from
folds.py. Its headline weakness is the train/val AUC gap -- Study A(408) read
0.735 / 0.691 / 0.685 on train / val / test -- and §5.10.7 asks whether four
standard variance-reduction moves close that gap WITHOUT costing inner-val
economics, each paired with a junk arm (noise features of the same width,
through the very same pipeline) so that a "gap closed" reading on the model
means something only if junk does not close it too.

  base   the unchanged model
  bag    symbol-block bagging: 10 HGBs, each fitted on a random 70% of the
         inner-train SYMBOLS (blocked by name, not by row), scores averaged
  rank   daily cross-sectional rank-ize: every feature -> within-day
         percentile rank; day-level columns (mkt_gap, us_SOXX, us_SPY) are
         constant within a day and are left as-is. A per-day transform, so
         applying it to train and val identically leaks nothing.
  es     honest early stopping: the LAST 20% of inner-train DAYS (after a
         PURGE gap) are held out, trees grown with max_iter in ES_GRID via
         warm-start, the count with the best held-out AUC is kept, then the
         model is refitted on all of inner-train with that count. Selection
         never touches inner-val, which stays a clean read.
  reg    strong regularisation: min_samples_leaf 100 -> 300, max_iter 200 -> 100

Per config x arm(model/junk) x N x fold this reports
  (a) AUC on inner-train, on inner-val, and the gap val - train  (headline)
  (b) hit@5 on inner-val, buyable-filtered (g2_probe.hit_at)
  (c) holding-accounting f=0 ann% on inner-val, k=5: nominate the daily top-10
      buyable names by score (g2_meta.nominate) and feed g2_meta.simulate with
      an all-True act (A(408) reference: hold median +71.5 train / +38.7 val)
  (d) econ ann% k=5 buyable-filtered (g2_probe.econ), Phase 0 continuity
and, per §5.10.7's joint prediction P-TWX-28, whether any ablation turns the
negative inner-val fold 2 non-negative under hold f=0.

A note the reader should not have to discover: sklearn's HGB defaults to
`early_stopping='auto'`, which ENABLES early stopping (random 10% of rows,
n_iter_no_change=10) whenever n_samples > 10000 -- true for every inner-train
here. So the "200 iters" of the base model is a ceiling, not the count; the
realised `n_iter_` is printed. The `es` ablation replaces that random-row
stopping with a time-ordered one; `reg` keeps the default so it changes only
the two knobs §5.10.7 names.

    .venv/bin/python tools/tw_xsec/g2_aprime_overfit.py --exec Datas/tw_xsec_exec.pkl \\
        --pool-def aprime --cache Datas/tw_xsec_aprime_stack.pkl
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.folds import PURGE, folds  # noqa: E402
from tools.tw_xsec.g2_meta import (K_LABEL, M_NOMINATE, N_GRID, ann,  # noqa: E402
                                   bench_0050, load_all, nominate, simulate, sub)
from tools.tw_xsec.g2_probe import econ, hit_at  # noqa: E402

K_TRADE = 5
CONFIGS = ("base", "bag", "rank", "es", "reg")
ARMS = ("model", "junk")
DAY_LEVEL = ("mkt_gap", "us_SOXX", "us_SPY")     # constant within a day: not rank-ized
N_BAGS, BAG_FRAC = 10, 0.70
ES_GRID = (25, 50, 100, 150, 200, 300)
ES_TAIL = 0.20
REF = {"train_auc": 0.735, "val_auc": 0.691, "hold_train": 71.5, "hold_val": 38.7}


# ── models ───────────────────────────────────────────────────────────────
def make_hgb(leaf: int = 100, iters: int = 200, **kw):
    """Phase 0 arm-3 hyper-parameters; extra kwargs only for the es ablation."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_depth=3, max_iter=iters, learning_rate=0.05, min_samples_leaf=leaf,
        l2_regularization=1.0, random_state=0, **kw)


def rankize(X: pd.DataFrame) -> pd.DataFrame:
    """Within-day percentile rank of every non-day-level column (NaN stays NaN)."""
    cols = [c for c in X.columns if c not in DAY_LEVEL]
    out = X.copy()
    out[cols] = X[cols].groupby(level=0, sort=False).rank(pct=True)
    return out


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(s)))


def fit_predict(cfg: str, Xtr: pd.DataFrame, ytr: pd.Series, Xiv: pd.DataFrame,
                rng: np.random.Generator) -> tuple[pd.Series, pd.Series, dict]:
    """Returns (score on inner-train rows, score on inner-val rows, info)."""
    info: dict = {}
    y = ytr.astype(int).to_numpy()
    if cfg == "rank":
        Xtr, Xiv = rankize(Xtr), rankize(Xiv)
    if cfg in ("base", "rank"):
        m = make_hgb().fit(Xtr, y)
        info["n_iter"] = int(m.n_iter_)
        return (pd.Series(m.predict_proba(Xtr)[:, 1], index=Xtr.index),
                pd.Series(m.predict_proba(Xiv)[:, 1], index=Xiv.index), info)
    if cfg == "reg":
        m = make_hgb(leaf=300, iters=100).fit(Xtr, y)
        info["n_iter"] = int(m.n_iter_)
        return (pd.Series(m.predict_proba(Xtr)[:, 1], index=Xtr.index),
                pd.Series(m.predict_proba(Xiv)[:, 1], index=Xiv.index), info)
    if cfg == "bag":
        syms = Xtr.index.get_level_values(1).unique().to_numpy()
        n_in = max(int(round(BAG_FRAC * len(syms))), 1)
        sym_tr = Xtr.index.get_level_values(1).to_numpy()
        acc_tr = np.zeros(len(Xtr)); acc_iv = np.zeros(len(Xiv))
        oob_sum = np.zeros(len(Xtr)); oob_n = np.zeros(len(Xtr))
        iters = []
        for _ in range(N_BAGS):
            chosen = set(rng.choice(syms, n_in, replace=False).tolist())
            inb = np.fromiter((s in chosen for s in sym_tr), dtype=bool, count=len(sym_tr))
            m = make_hgb().fit(Xtr[inb], y[inb])
            iters.append(int(m.n_iter_))
            p_tr = m.predict_proba(Xtr)[:, 1]
            acc_tr += p_tr; acc_iv += m.predict_proba(Xiv)[:, 1]
            oob_sum[~inb] += p_tr[~inb]; oob_n[~inb] += 1
        info["n_iter"] = int(np.median(iters))
        has = oob_n > 0
        info["oob_auc"] = _auc(y[has], oob_sum[has] / oob_n[has]) if has.sum() > 100 else np.nan
        return (pd.Series(acc_tr / N_BAGS, index=Xtr.index),
                pd.Series(acc_iv / N_BAGS, index=Xiv.index), info)
    if cfg == "es":
        days = Xtr.index.get_level_values(0).unique().sort_values()
        n_tail = max(int(round(ES_TAIL * len(days))), 1)
        tail = days[-n_tail:]
        head = days[:max(len(days) - n_tail - PURGE, 1)]      # purge gap before the tail
        d = Xtr.index.get_level_values(0)
        ih, it = d.isin(head), d.isin(tail)
        m = make_hgb(iters=ES_GRID[0], early_stopping=False, warm_start=True)
        best_auc, best_it = -1.0, ES_GRID[0]
        curve = []
        for it_n in ES_GRID:
            m.set_params(max_iter=it_n)
            m.fit(Xtr[ih], y[ih])
            a = _auc(y[it], m.predict_proba(Xtr[it])[:, 1])
            curve.append((it_n, a))
            if a > best_auc:
                best_auc, best_it = a, it_n
        info["n_iter"] = best_it
        info["es_curve"] = curve
        m = make_hgb(iters=best_it, early_stopping=False).fit(Xtr, y)
        return (pd.Series(m.predict_proba(Xtr)[:, 1], index=Xtr.index),
                pd.Series(m.predict_proba(Xiv)[:, 1], index=Xiv.index), info)
    raise ValueError(cfg)


# ── evaluation ───────────────────────────────────────────────────────────
def evaluate(tr: pd.DataFrame, iv: pd.DataFrame, s_tr: pd.Series, s_iv: pd.Series,
             Vw: pd.DataFrame, Ww: pd.DataFrame) -> dict:
    nom = nominate(iv, s_iv, M_NOMINATE)
    r0, rot = simulate(nom, pd.Series(True, index=nom.index), K_TRADE, Vw, Ww)
    return dict(auc_tr=_auc(tr.y, s_tr), auc_iv=_auc(iv.y, s_iv),
                hit5=hit_at(iv, s_iv, K_TRADE, K_LABEL, buyable=True),
                hold=ann(r0), rot=rot,
                econ=econ(iv, s_iv, K_TRADE, True)["ann"])


def run(data: dict, seed: int, quick: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for N in N_GRID:
        d = data[N]
        F = folds(len(d["dev"]))
        if quick:
            F = F[:1]
        cols = d["cols"]
        for fd in F:
            t0 = time.time()
            tr = sub(d["long"], d["dev"][fd.inner_train])
            iv = sub(d["long"], d["dev"][fd.inner_val])
            Vw = d["V"].loc[d["dev"][fd.inner_val]]
            Ww = d["W"].loc[d["dev"][fd.inner_val]]
            bench = bench_0050(Vw)
            X = {"model": (tr[cols], iv[cols])}
            # junk arm: same width, same column names (so rank-ize treats it identically)
            X["junk"] = (pd.DataFrame(rng.standard_normal((len(tr), len(cols))),
                                      index=tr.index, columns=cols),
                         pd.DataFrame(rng.standard_normal((len(iv), len(cols))),
                                      index=iv.index, columns=cols))
            for cfg in CONFIGS:
                for arm in ARMS:
                    Xtr, Xiv = X[arm]
                    s_tr, s_iv, info = fit_predict(cfg, Xtr, tr.y, Xiv, rng)
                    r = evaluate(tr, iv, s_tr, s_iv, Vw, Ww)
                    r.update(N=N, fold=fd.k, cfg=cfg, arm=arm, bench=bench,
                             n_iter=info.get("n_iter", np.nan),
                             oob_auc=info.get("oob_auc", np.nan),
                             es_curve=info.get("es_curve"))
                    rows.append(r)
            el = time.time() - t0
            note = "  ".join(
                f"{r['cfg']}{'' if r['arm'] == 'model' else '(j)'}:{int(r['n_iter'])}"
                for r in rows if r["N"] == N and r["fold"] == fd.k)
            print(f"   N={N} fold {fd.k}: {len(tr):6d} train rows / {len(iv):5d} val rows, "
                  f"{el:5.0f}s   realised iters -> {note}")
            for r in rows:
                if r["N"] == N and r["fold"] == fd.k and r["cfg"] == "es" and r["es_curve"]:
                    print(f"      es tail-AUC curve [{r['arm']}]: " +
                          " ".join(f"{it}:{a:.4f}" for it, a in r["es_curve"]))
    return pd.DataFrame(rows)


# ── reporting ────────────────────────────────────────────────────────────
def _row(g: pd.DataFrame, key: str, nf: int, fmt: str) -> str:
    v = g.set_index("fold")[key].reindex(range(1, nf + 1))
    return " ".join(("   n/a " if np.isnan(x) else format(x, fmt)) for x in v)


def report(t: pd.DataFrame, quick: bool) -> None:
    nf = 1 if quick else 4
    q1 = lambda s: float(np.percentile(s, 25))  # noqa: E731
    for N in N_GRID:
        tn = t[t.N == N]
        print(f"\n=== N={N}, k={K_TRADE}: (a) AUC inner-train / inner-val / gap (val - train) "
              f"[A(408) ref train {REF['train_auc']:.3f} val {REF['val_auc']:.3f} "
              f"gap {REF['val_auc'] - REF['train_auc']:+.3f}] ===")
        print(f"   {'cfg':5s} {'arm':5s} | " + " ".join(f"{'tr f'+str(i):>7s}" for i in range(1, nf + 1))
              + " | " + " ".join(f"{'val f'+str(i):>7s}" for i in range(1, nf + 1))
              + " | " + " ".join(f"{'gap f'+str(i):>7s}" for i in range(1, nf + 1))
              + f" | {'tr med':>7s} {'val med':>7s} {'gap med':>7s} {'gap Q1':>7s} {'gap max':>7s}")
        for cfg in CONFIGS:
            for arm in ARMS:
                g = tn[(tn.cfg == cfg) & (tn.arm == arm)]
                gap = g.auc_iv - g.auc_tr
                print(f"   {cfg:5s} {arm:5s} | {_row(g, 'auc_tr', nf, '7.4f')} | "
                      f"{_row(g, 'auc_iv', nf, '7.4f')} | "
                      f"{_row(g.assign(gap=gap), 'gap', nf, '+7.4f')} | "
                      f"{g.auc_tr.median():7.4f} {g.auc_iv.median():7.4f} {gap.median():+7.4f} "
                      f"{q1(gap):+7.4f} {gap.max():+7.4f}")
        bag = tn[(tn.cfg == "bag") & (tn.arm == "model")]
        if bag.oob_auc.notna().any():
            print(f"   (bag, model: out-of-bag AUC on inner-train per fold "
                  f"{_row(bag, 'oob_auc', nf, '7.4f')} -- the in-sample train AUC above "
                  f"mixes in-bag and out-of-bag symbols)")

        print(f"\n=== N={N}, k={K_TRADE}: (b) hit@5 buyable  (c) hold f=0 ann% @58.5  "
              f"(d) econ k=5 ann% buyable  [inner-val; A(408) ref hold val median "
              f"{REF['hold_val']:+.1f}] ===")
        print(f"   {'cfg':5s} {'arm':5s} | {'hit@5':>6s} | "
              + " ".join(f"{'hold f'+str(i):>8s}" for i in range(1, nf + 1))
              + f" | {'median':>7s} {'Q1':>7s} {'rot':>5s} | {'econ med':>8s} {'econ Q1':>8s} | "
              f"{'0050 o/n':>8s}")
        for cfg in CONFIGS:
            for arm in ARMS:
                g = tn[(tn.cfg == cfg) & (tn.arm == arm)]
                print(f"   {cfg:5s} {arm:5s} | {g.hit5.median():6.3f} | "
                      f"{_row(g, 'hold', nf, '+8.1f')} | {g.hold.median():+7.1f} {q1(g.hold):+7.1f} "
                      f"{g.rot.median():5.2f} | {g.econ.median():+8.1f} {q1(g.econ):+8.1f} | "
                      f"{g.bench.median():+8.1f}")
        print(f"   random hit@5 = K_label/N = {K_LABEL / N:.3f}")

        # deltas vs base, model arm minus junk arm's own delta
        print(f"\n   N={N}: ablation minus base, median over folds (model arm; junk arm's own "
              f"delta in parentheses = what the pipeline change does to noise):")
        print(f"   {'cfg':5s} | {'d gap':>16s} | {'d val AUC':>16s} | {'d hit@5':>16s} | "
              f"{'d hold f=0':>16s} | {'d econ':>16s}")
        base = {arm: tn[(tn.cfg == "base") & (tn.arm == arm)].set_index("fold") for arm in ARMS}
        for cfg in CONFIGS[1:]:
            cells = []
            for key in ("gap", "auc_iv", "hit5", "hold", "econ"):
                dd = {}
                for arm in ARMS:
                    g = tn[(tn.cfg == cfg) & (tn.arm == arm)].set_index("fold")
                    b = base[arm]
                    if key == "gap":
                        dd[arm] = ((g.auc_iv - g.auc_tr) - (b.auc_iv - b.auc_tr)).median()
                    else:
                        dd[arm] = (g[key] - b[key]).median()
                f = "+7.4f" if key in ("gap", "auc_iv", "hit5") else "+7.1f"
                cells.append(f"{dd['model']:{f}} ({dd['junk']:{f}})")
            print(f"   {cfg:5s} | " + " | ".join(cells))

    # P-TWX-28: does any ablation lift inner-val fold 2 (the negative fold) to >= 0?
    print("\n=== P-TWX-28: inner-val fold 2 under hold f=0 -- does any ablation turn it "
          "non-negative? (prediction: none does; it is regime, not variance) ===")
    if quick:
        print("   n/a in --quick (fold 1 only)")
    else:
        for N in N_GRID:
            tn = t[(t.N == N) & (t.arm == "model") & (t.fold == 2)].set_index("cfg")
            b = tn.loc["base", "hold"]
            print(f"   N={N} k={K_TRADE}: base fold-2 hold f=0 = {b:+.1f}%  "
                  f"(0050 o/n same window {tn.loc['base', 'bench']:+.1f}%)")
            for cfg in CONFIGS[1:]:
                v = tn.loc[cfg, "hold"]
                print(f"      {cfg:5s} fold-2 = {v:+7.1f}%  (d {v - b:+6.1f})  -> "
                      f"{'NON-NEGATIVE' if v >= 0 else 'still negative'}")
        if all(t[(t.N == N) & (t.arm == "model") & (t.fold == 2) & (t.cfg != 'base')].hold.lt(0).all()
               for N in N_GRID):
            print("   -> P-TWX-28 HOLDS: fold 2 stays negative under all four ablations at both N.")
        else:
            print("   -> P-TWX-28 FAILS for at least one ablation/N above.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default=None,
                    help="pickle of the stacked frames (g2_meta.load_all format; shareable)")
    ap.add_argument("--pool-def", default="aprime", choices=("legacy", "aprime"),
                    help="legacy = Study A(408) pool; aprime = design §5.8")
    ap.add_argument("--quick", action="store_true", help="fold 1 only (smoke test)")
    ap.add_argument("--out", default=None, help="optional TSV of every (cfg, arm, N, fold) row")
    a = ap.parse_args()

    t0 = time.time()
    data = load_all(a.exec_pkl, a.start, a.cache, a.pool_def)
    if data.get("pool_def", "legacy") != a.pool_def:
        print(f"WARNING: cache was built with pool_def={data.get('pool_def', 'legacy')!r}, "
              f"requested {a.pool_def!r} -- using the cache's pool")
    print(f"pool_def={data.get('pool_def', 'legacy')}  seed={a.seed}  quick={a.quick}  "
          f"load {time.time() - t0:.0f}s")
    for N in N_GRID:
        d = data[N]
        print(f"N={N}: DEV {len(d['dev'])} days {d['dev'][0].date()}..{d['dev'][-1].date()}  "
              f"rows={len(d['long'])}  features={len(d['cols'])}")
    print(f"configs={CONFIGS}  arms={ARMS}  bags={N_BAGS}x{BAG_FRAC:.0%} symbols  "
          f"es grid={ES_GRID} on last {ES_TAIL:.0%} of inner-train days (purge {PURGE})  "
          f"reg leaf=300 iters=100  k={K_TRADE} M_nominate={M_NOMINATE} K_label={K_LABEL}")
    print("\n=== fitting (inner-train -> inner-val only) ===")
    t1 = time.time()
    t = run(data, a.seed, a.quick)
    print(f"   fitting done in {time.time() - t1:.0f}s")
    if a.out:
        t.drop(columns=["es_curve"]).to_csv(a.out, sep="\t", index=False, float_format="%.5f")
        print(f"   rows -> {a.out}")
    report(t, a.quick)
    print(f"\n   total {time.time() - t0:.0f}s")
    print("\n   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
