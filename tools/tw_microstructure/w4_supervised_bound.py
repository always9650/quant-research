"""W4 -- supervised upper bound on the TW hygiene pool (design §5.2, frozen 2026-09-17).

One question: is there anything learnable in this panel?  LightGBM tail
classifier (g2_tail_clf recipe) on two legs, each with its own cost tier:

  intra  decide <= 09:30, buy vwap_c03 (09:30-10:00), sell vwap_c10 (13:00-13:25), 43.5 bps
  over   decide 13:00,    buy vwap_c10,               sell vwap_c01(t+1),          58.5 | 38.0 bps

Features = W2 strong_test list per target (intra_1000 / over), minus entry-overlap
cells (already excluded there) and the two unbuyable lock flags; all ranked
cross-sectionally inside the pool each day.  Label y = 1 iff pool-relative
return >= day's 98th pool percentile (q=2%); q=5% ablation.

Protocol: tw_xsec folds (purge 41), every reading on inner-val; the four DEV
test faces and the spent 2025-26 face are never touched.  k = 10 fixed.

Arms: main, label_q5, junk (N draws, p95), positive_control, label_shuffle,
fixed_tree; random-k null (p50 = the zero-parameter rule, p95), circular-roll
null of the score, 0050 unmasked.

Gate (frozen): (1) precision@10 median > junk p95 median, else closed (econ not
read); (2) net median > random-k p50 median AND Q1 > random-k p50 per fold;
(3) pass but net <= 0 -> "learnable, not monetisable".

    uv run --no-sync python -m tools.tw_microstructure.w4_supervised_bound
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

from tools.feature_diagnostics.tw_layer1 import (DEV_START, END, OUT_DIR as L1_DIR, build_features,
                                                 build_targets, db_panels, load_all)
from tools.tw_tristate.common import block_boot_ci, load_flag_panels, md
from tools.tw_xsec.common import get_engine
from tools.tw_xsec.folds import dev_index, folds

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPORTS = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_microstructure", "reports")
DATAS = os.path.join(PROJECT_ROOT, "Datas")
PURGE = 41
K = 10
K_SHAPE = (5, 20)
Q_MAIN, Q_ABL = 0.02, 0.05
UNBUYABLE = ("locked_1300_up", "locked_am_up")
LEGS = {
    "intra": dict(target="intra_1000", entry="c03", exit="c10", cost=43.5, ladder=(43.5, 32.1, 23.0),
                  pool_excl="locked_am_up", shift_exit=0),
    "over": dict(target="over", entry="c10", exit="c01", cost=58.5, ladder=(58.5, 47.1, 38.0),
                 pool_excl="locked_1300_up", shift_exit=1),
}
LGB_PARAMS = dict(objective="binary", n_estimators=600, learning_rate=0.05, num_leaves=31, max_depth=5,
                  min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, n_jobs=-1, verbose=-1)
ROLL_OFFSETS = tuple(range(25, 525, 25))


# ── data ─────────────────────────────────────────────────────────────────
def feature_lists() -> dict[str, list[str]]:
    st = pd.read_csv(os.path.join(L1_DIR, "strong_test.tsv"), sep="\t")
    out = {}
    for leg, cfg in LEGS.items():
        f = st[(st.target == cfg["target"]) & (st.flag == "strong_test")]["feature"].tolist()
        out[leg] = [x for x in f if x not in UNBUYABLE]
    return out


def leg_frames(leg: str, cp: dict, pools: dict, hyg: pd.DataFrame):
    cfg = LEGS[leg]
    ent, ex = cp[f"vwap_{cfg['entry']}"], cp[f"vwap_{cfg['exit']}"].shift(-cfg["shift_exit"])
    R = ex / ent - 1.0
    slip = 0.5 * (cp[f"rs_{cfg['entry']}"] + cp[f"rs_{cfg['exit']}"].shift(-cfg["shift_exit"]))
    slip = slip.fillna(slip.stack().median())
    ok = hyg & ~pools[cfg["pool_excl"]].fillna(False).astype(bool) & R.notna()
    return R, slip, ok


def rank_in_pool(F: dict, names: list[str], ok: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {n: F[n][1].where(ok).rank(axis=1, pct=True) for n in names}


def labels(R: pd.DataFrame, ok: pd.DataFrame, qs=(Q_MAIN, Q_ABL)) -> dict[float, pd.DataFrame]:
    Rp = R.where(ok)
    pct = Rp.sub(Rp.mean(axis=1), axis=0).rank(axis=1, pct=True)
    return {q: pct.ge(1.0 - q).where(pct.notna()) for q in qs}


def stack_all(F: dict, Y: dict, days: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    def st(fr):
        z = fr.loc[days].stack(future_stack=True)
        z.index.names = ["date", "sym"]
        return z
    X = pd.concat({n: st(F[n]) for n in names}, axis=1)
    for q, y in Y.items():
        X[f"y{q}"] = st(y)
    X = X.dropna(subset=names + [f"y{Q_MAIN}"])
    for q in Y:
        X[f"y{q}"] = X[f"y{q}"].astype(float)
    return X


# ── model ────────────────────────────────────────────────────────────────
def fit(Xtr, ytr, Xva=None, yva=None, seed: int = 0, n_fixed: int | None = None):
    import lightgbm as lgb
    prm = dict(LGB_PARAMS, random_state=seed)
    if n_fixed is not None:
        prm["n_estimators"] = n_fixed
    m = lgb.LGBMClassifier(**prm)
    if n_fixed is None:
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        m.fit(Xtr, ytr)
    return m


def score_panel(m, rows: pd.DataFrame, names: list[str], index, columns) -> pd.DataFrame:
    s = pd.Series(m.predict_proba(rows[names])[:, 1], index=rows.index)
    return s.unstack("sym").reindex(index=index, columns=columns)


# ── accounting (one-day legs, bps/day) ───────────────────────────────────
def top_k(sc: pd.DataFrame, ok: pd.DataFrame, k: int) -> pd.DataFrame:
    return sc.where(ok).rank(axis=1, ascending=False, method="first").le(k)


def day_net(R, slip, M, cost_bps: float, with_slip: bool) -> pd.Series:
    c = cost_bps / 1e4 + (slip if with_slip else 0.0)
    return (R - c).where(M).mean(axis=1)


def econ(sc, R, slip, ok, days, k, cost, with_slip=False) -> tuple[float, pd.Series, pd.DataFrame]:
    M = top_k(sc.loc[days], ok.loc[days], k)
    s = day_net(R.loc[days], slip.loc[days], M, cost, with_slip)
    return float(s.mean() * 1e4), s, M


def prec_at_k(sc, ok, y, days, k) -> tuple[float, float]:
    M = top_k(sc.loc[days], ok.loc[days], k)
    yb = y.loc[days].fillna(False).astype(bool)
    n = M.sum(axis=1).replace(0, np.nan)
    prec = float(((M & yb).sum(axis=1) / n).mean())
    base = float(yb.where(ok.loc[days]).sum(axis=1).div(ok.loc[days].sum(axis=1).replace(0, np.nan)).mean())
    return prec, base


def random_k_null(R, slip, ok, days, k, cost, draws, rng) -> np.ndarray:
    """draws x 1: mean over days of the net of k uniformly random pool names."""
    Rn = (R - cost / 1e4).loc[days].to_numpy()
    okn = ok.loc[days].to_numpy()
    out = np.empty(draws)
    for i in range(draws):
        u = rng.random(okn.shape)
        u[~okn] = -1.0
        kth = -np.sort(-u, axis=1)[:, k - 1:k]
        M = (u >= kth) & okn
        picked = np.where(M, Rn, np.nan)
        with np.errstate(invalid="ignore"):
            out[i] = np.nanmean(np.nansum(picked, axis=1) / M.sum(axis=1))
    return out * 1e4


def q1(v) -> float:
    return float(np.sort(np.asarray(v, dtype=float))[1])


# ── main ─────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPORTS, "w004_supervised_bound_tables.md"))
    ap.add_argument("--tsv", default=os.path.join(REPORTS, "w004_supervised_bound.tsv"))
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--legs", default="intra,over")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    idx, cols, cp, pools, adj = load_all()
    engine = get_engine()
    db = db_panels(idx, cols, engine)
    db["flags"] = load_flag_panels(idx, cols, engine)
    us = pd.read_pickle(os.path.join(DATAS, "tw_us_prevnight.pkl"))["prevnight"].reindex(index=idx, columns=cols)
    F = build_features(idx, cols, cp, pools, adj, db, us)
    hyg = pools["hygiene"].fillna(False).astype(bool)
    dev = dev_index(idx)
    FL = folds(len(dev), PURGE)
    feats = feature_lists()
    print(f"loaded {time.time()-t0:.0f}s | DEV {len(dev)} d {dev[0].date()}..{dev[-1].date()} | "
          f"features intra {len(feats['intra'])} / over {len(feats['over'])}", flush=True)
    for f in FL:
        print(f"  f{f.k}: inner-train {dev[f.inner_train][0].date()}..{dev[f.inner_train][-1].date()} | "
              f"inner-val {dev[f.inner_val][0].date()}..{dev[f.inner_val][-1].date()}", flush=True)

    rows, lines = [], [f"# W004 supervised upper-bound tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", ""]
    verdicts = {}
    for leg in a.legs.split(","):
        cfg, names = LEGS[leg], feats[leg]
        R, slip, ok = leg_frames(leg, cp, pools, hyg)
        Fr = rank_in_pool(F, names, ok)
        Y = labels(R, ok)
        D = stack_all(Fr, Y, dev, names)
        b0050 = R["0050"]
        pool_mean = float(R.where(ok).loc[dev].stack().mean() * 1e4)
        print(f"\n[{leg}] rows {len(D):,} | pos rate {D[f'y{Q_MAIN}'].mean():.4f} | pool gross mean {pool_mean:+.1f} bps "
              f"| features {names}", flush=True)
        per = {}

        def rec(arm, k_, val, prec, base, **extra):
            per.setdefault(arm, {}).setdefault("net", []).append(val)
            per[arm].setdefault("prec", []).append(prec)
            rows.append(dict(leg=leg, arm=arm, fold=k_, net_bps=val, prec_at_10=prec, base_rate=base, **extra))

        junk_net = np.full((a.junk, 4), np.nan)
        junk_prec = np.full((a.junk, 4), np.nan)
        null_p50, null_p95, roll95, b_f, imp = [], [], [], [], {}
        daily_main, picks_vol = [], []
        for i, f in enumerate(FL):
            it, iv = dev[f.inner_train], dev[f.inner_val]
            iv = iv[ok.loc[iv].sum(axis=1).ge(30).to_numpy()]
            tr = D.loc[it[0]:it[-1]]
            va = D.loc[iv[0]:iv[-1]]
            Xtr, Xva = tr[names], va[names]
            ymain = Y[Q_MAIN]
            # random-k null (the zero-parameter rule = p50)
            nul = random_k_null(R, slip, ok, iv, K, cfg["cost"], a.draws, rng)
            null_p50.append(float(np.percentile(nul, 50)))
            null_p95.append(float(np.percentile(nul, 95)))
            b_f.append(float(b0050.reindex(iv).mean() * 1e4))
            # main + ablation
            for q in (Q_MAIN, Q_ABL):
                m = fit(Xtr, tr[f"y{q}"].astype(int), Xva, va[f"y{q}"].astype(int), a.seed)
                sc = score_panel(m, va, names, iv, cols)
                v, s, M = econ(sc, R, slip, ok, iv, K, cfg["cost"])
                pr, base = prec_at_k(sc, ok, ymain, iv, K)
                arm = "main" if q == Q_MAIN else "label_q5"
                extra = {"best_iter": int(m.best_iteration_ or LGB_PARAMS["n_estimators"])}
                if q == Q_MAIN:
                    for c_ in cfg["ladder"]:
                        extra[f"net@{c_:g}"] = econ(sc, R, slip, ok, iv, K, c_)[0]
                        extra[f"net_slip@{c_:g}"] = econ(sc, R, slip, ok, iv, K, c_, with_slip=True)[0]
                    for kk in K_SHAPE:
                        extra[f"net_k{kk}"] = econ(sc, R, slip, ok, iv, kk, cfg["cost"])[0]
                    extra["gross"] = econ(sc, R, slip, ok, iv, K, 0.0)[0]
                    ci = block_boot_ci((s * 1e4).to_numpy(), block=5, reps=1000, rng=rng)
                    extra["ci_lo"], extra["ci_hi"] = ci
                    extra["pct_days_pos"] = float((s > 0).mean())
                    daily_main.append(s)
                    for nm, g in zip(names, m.booster_.feature_importance("gain")):
                        imp[nm] = imp.get(nm, 0.0) + float(g)
                    picks_vol.append(float(Fr["vol20_t1"].loc[iv].where(M).stack().mean()) if "vol20_t1" in Fr else np.nan)
                    # circular-roll null of the DEV-wide score
                    sc_dev = score_panel(m, D, names, dev, cols)
                    rv = []
                    for off in ROLL_OFFSETS:
                        sr = pd.DataFrame(np.roll(sc_dev.to_numpy(), off, axis=0), index=dev, columns=cols)
                        rv.append(econ(sr, R, slip, ok, iv, K, cfg["cost"])[0])
                    roll95.append(float(np.percentile(rv, 95)))
                rec(arm, f.k, v, pr, base, **extra)
            # fixed-tree, label-shuffle, positive control
            mf = fit(Xtr, tr[f"y{Q_MAIN}"].astype(int), seed=a.seed, n_fixed=200)
            scf = score_panel(mf, va, names, iv, cols)
            rec("fixed_tree", f.k, econ(scf, R, slip, ok, iv, K, cfg["cost"])[0], *prec_at_k(scf, ok, ymain, iv, K))
            perm = lambda z: pd.Series(rng.permutation(z.to_numpy()), index=z.index)  # noqa: E731
            ysh = tr[f"y{Q_MAIN}"].groupby(level=0, group_keys=False).apply(perm)
            yshv = va[f"y{Q_MAIN}"].groupby(level=0, group_keys=False).apply(perm)
            msh = fit(Xtr, ysh.astype(int), Xva, yshv.astype(int), a.seed)
            ssh = score_panel(msh, va, names, iv, cols)
            rec("label_shuffle", f.k, econ(ssh, R, slip, ok, iv, K, cfg["cost"])[0], *prec_at_k(ssh, ok, ymain, iv, K))
            c1, c2 = names[0], names[1]
            z = 0.6 * tr[c1] + 0.4 * tr[c2] + 0.10 * pd.Series(rng.normal(size=len(tr)), index=tr.index)
            zv = 0.6 * va[c1] + 0.4 * va[c2] + 0.10 * pd.Series(rng.normal(size=len(va)), index=va.index)
            ypc = z.groupby(level=0).rank(pct=True).ge(1 - Q_MAIN)
            ypc_v = zv.groupby(level=0).rank(pct=True).ge(1 - Q_MAIN)
            mpc = fit(Xtr, ypc.astype(int), Xva, ypc_v.astype(int), a.seed)
            spc = score_panel(mpc, va, names, iv, cols)
            ypc_panel = ypc_v.unstack("sym").reindex(index=iv, columns=cols)
            rec("positive_control", f.k, econ(spc, R, slip, ok, iv, K, cfg["cost"])[0], *prec_at_k(spc, ok, ypc_panel, iv, K))
            # junk arm
            for j in range(a.junk):
                Xj = pd.DataFrame(rng.random((len(tr), len(names))), index=tr.index, columns=names)
                Xjv = pd.DataFrame(rng.random((len(va), len(names))), index=va.index, columns=names)
                mj = fit(Xj, tr[f"y{Q_MAIN}"].astype(int), Xjv, va[f"y{Q_MAIN}"].astype(int), a.seed + j)
                sj = pd.Series(mj.predict_proba(Xjv)[:, 1], index=va.index).unstack("sym").reindex(index=iv, columns=cols)
                junk_net[j, i] = econ(sj, R, slip, ok, iv, K, cfg["cost"])[0]
                junk_prec[j, i], _ = prec_at_k(sj, ok, ymain, iv, K)
            print(f"  [{leg}] f{f.k} {time.time()-t0:.0f}s | main net {per['main']['net'][-1]:+.1f} prec {per['main']['prec'][-1]:.3f} "
                  f"| rand-k p50 {null_p50[-1]:+.1f} p95 {null_p95[-1]:+.1f} | junk p95 net {np.percentile(junk_net[:, i], 95):+.1f} "
                  f"prec {np.percentile(junk_prec[:, i], 95):.3f} | 0050 {b_f[-1]:+.1f}", flush=True)

        # ── gate ──
        mn, mp = np.array(per["main"]["net"]), np.array(per["main"]["prec"])
        jn95, jp95 = np.percentile(junk_net, 95, axis=0), np.percentile(junk_prec, 95, axis=0)
        n50 = np.array(null_p50)
        base = float(np.median([r["base_rate"] for r in rows if r["leg"] == leg and r["arm"] == "main"]))
        g1 = float(np.median(mp)) > float(np.median(jp95))
        g2 = bool(g1 and (np.median(mn) > np.median(n50)) and int((mn > n50).sum()) >= 3)   # Q1-style: >= 3/4 folds
        g3 = bool(g2 and np.median(mn) <= 0)
        verdict = ("GateFail (precision ≤ junk p95 → 無可學結構)" if not g1 else
                   "GateFail (econ ≤ 零參數規則)" if not g2 else
                   "可學但不可變現 (net ≤ 0)" if g3 else "過門檻 (net > 0；仍為 exploratory)")
        verdicts[leg] = verdict
        shuffle_p = float(np.median(per["label_shuffle"]["prec"]))
        pc_p = float(np.median(per["positive_control"]["prec"]))
        lift = float(np.median(mp)) / base if base else np.nan
        for i, f in enumerate(FL):
            rows.append(dict(leg=leg, arm="junk_p95", fold=f.k, net_bps=jn95[i], prec_at_10=jp95[i]))
            rows.append(dict(leg=leg, arm="null_random_k_p50", fold=f.k, net_bps=n50[i]))
            rows.append(dict(leg=leg, arm="null_random_k_p95", fold=f.k, net_bps=null_p95[i]))
            rows.append(dict(leg=leg, arm="null_roll_p95", fold=f.k, net_bps=roll95[i]))
            rows.append(dict(leg=leg, arm="bench_0050_gross", fold=f.k, net_bps=b_f[i]))
        tot = sum(imp.values()) or 1.0
        gain = sorted(((nm, g / tot) for nm, g in imp.items()), key=lambda z: -z[1])
        daily = pd.concat(daily_main).sort_index()
        per_year = daily.groupby(daily.index.year).mean() * 1e4
        fmt = lambda v: np.array2string(np.asarray(v, dtype=float), precision=1, floatmode="fixed")  # noqa: E731
        fmt3 = lambda v: np.array2string(np.asarray(v, dtype=float), precision=3, floatmode="fixed")  # noqa: E731
        main_rows = [r for r in rows if r["leg"] == leg and r["arm"] == "main"]
        ladder = pd.DataFrame([{k_: r.get(k_) for k_ in ("fold", "gross") + tuple(f"net@{c:g}" for c in cfg["ladder"])
                                + tuple(f"net_slip@{c:g}" for c in cfg["ladder"]) + tuple(f"net_k{kk}" for kk in K_SHAPE)
                                + ("ci_lo", "ci_hi", "pct_days_pos", "best_iter")} for r in main_rows])
        lines += [f"## {leg} — {cfg['target']} (buy vwap_{cfg['entry']}, sell vwap_{cfg['exit']}{'(t+1)' if cfg['shift_exit'] else ''}; "
                  f"k={K}; cost {cfg['cost']} bps; inner-val, 4 folds)", "",
                  f"**Verdict: {verdict}**", "",
                  f"- pool gross mean (DEV, ok cells): {pool_mean:+.1f} bps/day; rows {len(D):,}; positive rate {D[f'y{Q_MAIN}'].mean():.4f}; features ({len(names)}): {', '.join(names)}",
                  f"- main net folds {fmt(mn)} med {np.median(mn):+.1f} Q1 {q1(mn):+.1f} | random-k p50 {fmt(n50)} med {np.median(n50):+.1f} | random-k p95 {fmt(null_p95)} | junk p95 net {fmt(jn95)} | roll p95 {fmt(roll95)} | 0050 gross {fmt(b_f)}",
                  f"- precision@10 main {fmt3(mp)} med {np.median(mp):.3f} | junk p95 {fmt3(jp95)} med {np.median(jp95):.3f} | base {base:.4f} | lift {lift:.2f}× | label_shuffle med {shuffle_p:.3f} | positive_control med {pc_p:.3f} | fixed_tree med {np.median(per['fixed_tree']['prec']):.3f} / net {np.median(per['fixed_tree']['net']):+.1f} | label_q5 prec {np.median(per['label_q5']['prec']):.3f} / net {np.median(per['label_q5']['net']):+.1f}",
                  f"- gate: (1) precision {'PASS' if g1 else 'FAIL'}; (2) econ vs zero-param {'PASS' if g2 else ('FAIL' if g1 else 'not read')}; (3) net>0 {'yes' if (g2 and not g3) else 'no'}",
                  f"- per-year main net (bps/day): " + " ".join(f"{y}:{v:+.1f}" for y, v in per_year.items()) + f" | %days>0 {float((daily > 0).mean()):.2f} | mean vol20 rank of picks {np.nanmean(picks_vol):.3f}",
                  f"- feature gain: " + ", ".join(f"{nm} {g:.1%}" for nm, g in gain[:10]), "",
                  "### cost ladder / k shape (main arm, per fold)", "", md(ladder.round(3)), ""]
        print("\n".join(lines[-9:-3]), flush=True)

    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.tsv, sep="\t", index=False, float_format="%.4f")
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nverdicts {verdicts}\nwrote {a.out} / {a.tsv} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
