"""HD000 -- instrument reconciliation against the W4 anchor (design.md §5 / §7 P0-b).

Two steps:

1. `--reconcile`: re-run the W4 recipe *exactly* (its own stack / labels / fit / top-10 econ,
   imported read-only from `tools.tw_microstructure.w4_supervised_bound`) on the W4 pool and the
   inner-val face, then push the same scores through `panel.per_trade_net` to show the new
   accounting reproduces W4's numbers: overnight net@58.5 med +6.3 (folds +31.3/-14.8/+3.3/+9.4),
   net@38.0 med +26.9; intraday net@43.5 med -91.5.  Tolerance ±1.0 bps on the medians.

2. `--anchor`: the W4 recipe (W2-only features, tail q=2%, top-10) as a *full* unified-panel
   variant on the campaign's own pool (buyability filter), the fixed name hold-out and the TEST
   face, with every control arm -> TSV rows HD000-over / HD000-intra and reports/hd_000.md.
   This is the `w4_anchor` column every later trial carries.

    uv run --no-sync python -m tools.tw_handbook_dl.anchor_w4 --reconcile
    nohup uv run --no-sync python -m tools.tw_handbook_dl.anchor_w4 --anchor > logs/hd_000_anchor.log 2>&1 &
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning)

from tools.feature_diagnostics.tw_layer1 import build_features, db_panels  # noqa: E402
from tools.tw_microstructure import w4_supervised_bound as w4  # noqa: E402  (read-only import)
from tools.tw_tristate.common import load_flag_panels, md  # noqa: E402
from tools.tw_xsec.common import get_engine  # noqa: E402
from tools.tw_handbook_dl import panel as P  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading  # noqa: E402
from tools.tw_handbook_dl.legs import build_leg, load_base  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import run_variant  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_handbook_dl")
REPORTS = os.path.join(CAMP, "reports")
TSV = os.path.join(CAMP, "handbook_dl_results.tsv")
DATAS = os.path.join(PROJECT_ROOT, "Datas")
W4_REF = {"over": {"58.5": [31.3, -14.8, 3.3, 9.4], "38.0": 26.9}, "intra": {"43.5": [-124.7, -101.5, -81.6, -80.9]}}
LEG_MAP = {"over": "overnight", "intra": "intraday_0930", "intra1000": "intraday_1000"}   # W4 intra = decide <= 09:30, buy vwap_c03
# intra1000 (P4 HD013 anchor): the W4 intra recipe (same W2-only <= 09:30 feature list, tail q=2%, top-10) scored on the
# 10:00 leg (buy vwap_c04); W4 itself never ran this leg, so it has no reconciliation reference -- anchor only.
FEAT_KEY = {"over": "over", "intra": "intra", "intra1000": "intra"}
TAU_OF = {"over": "13:00", "intra": "09:30", "intra1000": "10:00"}
TOL = 1.0


def load_features():
    idx, cols, cp, pools, adj = load_base()
    engine = get_engine()
    db = db_panels(idx, cols, engine)
    db["flags"] = load_flag_panels(idx, cols, engine)
    us = pd.read_pickle(os.path.join(DATAS, "tw_us_prevnight.pkl"))["prevnight"].reindex(index=idx, columns=cols)
    F = build_features(idx, cols, cp, pools, adj, db, us)
    return idx, cols, cp, pools, F


def reconcile(idx, cols, cp, pools, F, G: Grading, legs=("over", "intra")) -> list[str]:
    """Exact W4 re-run + accounting cross-check (inner-val, W4 pool, no name hold-out)."""
    hyg = pools["hygiene"].fillna(False).astype(bool)
    feats = w4.feature_lists()
    dev = G.dev
    lines = ["## 1. W4 reconciliation (inner-val, W4 pool, W4 stack / fit / top-10; ±1.0 bps on medians)", ""]
    ok_all = True
    rows = []
    for leg in legs:
        cfg, names = w4.LEGS[leg], feats[leg]
        R, slip, ok = w4.leg_frames(leg, cp, pools, hyg)
        Fr = w4.rank_in_pool(F, names, ok)
        Y = w4.labels(R, ok)
        D = w4.stack_all(Fr, Y, dev, names)
        L = build_leg(LEG_MAP[leg], idx, cols, cp, pools, w4_pool=True)
        for f in G.folds:
            it, iv = G.days(f, "inner_train"), G.days(f, "inner_val")
            iv = iv[ok.loc[iv].sum(axis=1).ge(30).to_numpy()]
            tr, va = D.loc[it[0]:it[-1]], D.loc[iv[0]:iv[-1]]
            m = w4.fit(tr[names], tr[f"y{w4.Q_MAIN}"].astype(int), va[names], va[f"y{w4.Q_MAIN}"].astype(int), 0)
            sc = w4.score_panel(m, va, names, iv, cols)
            rec = {"leg": leg, "fold": f.k}
            for c in cfg["ladder"]:
                w4_net = w4.econ(sc, R, slip, ok, iv, w4.K, c)[0]
                M = P.select_actions(sc.loc[iv], None, L.ok.loc[iv] & sc.loc[iv].notna(), "topk", 0.0, 10)
                new_net = P.per_trade_net(L.net(c).loc[iv], M)[0]
                rec[f"w4@{c:g}"], rec[f"panel@{c:g}"] = round(w4_net, 2), round(new_net, 2)
            rows.append(rec)
            print(f"  [{leg}] f{f.k} " + " ".join(f"{k}={v}" for k, v in rec.items() if k not in ("leg", "fold")), flush=True)
        df = pd.DataFrame([r for r in rows if r["leg"] == leg])
        for c in cfg["ladder"]:
            ref = W4_REF[leg].get(f"{c:g}")
            med_w4, med_new = float(df[f"w4@{c:g}"].median()), float(df[f"panel@{c:g}"].median())
            acc_ok = float(np.abs(df[f"w4@{c:g}"] - df[f"panel@{c:g}"]).max()) <= 1e-6
            if ref is None:
                lines.append(f"- {leg} net@{c:g}: W4 re-run med {med_w4:+.1f} | panel accounting med {med_new:+.1f} | accounting identical {acc_ok}")
                ok_all &= acc_ok
                continue
            ref_med = float(np.median(ref)) if isinstance(ref, list) else float(ref)
            hit = abs(med_w4 - ref_med) <= TOL and abs(med_new - ref_med) <= TOL and acc_ok
            ok_all &= hit
            lines.append(f"- {leg} net@{c:g}: W004 report med {ref_med:+.1f}"
                         + (f" (folds {ref})" if isinstance(ref, list) else "")
                         + f" | W4 re-run med {med_w4:+.1f} | panel accounting med {med_new:+.1f} | accounting identical {acc_ok} | {'PASS' if hit else 'FAIL'}")
    lines += ["", md(pd.DataFrame(rows)), "", f"**Reconciliation {'PASS' if ok_all else 'FAIL'}**", ""]
    return lines, ok_all


def anchor(idx, cols, cp, pools, F, G: Grading, n_junk: int, seed: int, legs=("over", "intra")) -> tuple[list[str], list[dict]]:
    """W4 recipe as a full unified-panel variant on the campaign pool / TEST face / name hold-out."""
    feats = w4.feature_lists()
    lines, tsv_rows, results = ["## 2. W4 anchor as a unified-panel variant (campaign pool + buyability, TEST face, name hold-out)", ""], [], {}
    for leg in legs:
        t0 = time.time()
        names = feats[FEAT_KEY[leg]]
        L = build_leg(LEG_MAP[leg], idx, cols, cp, pools, w4_pool=False)
        Fr = {n: F[n][1].where(L.ok).rank(axis=1, pct=True) for n in names}
        print(f"\n[{leg}] pool cells (DEV) {int(L.ok.loc[G.dev].sum().sum()):,} | features {len(names)}", flush=True)
        out = run_variant("tail", Fr, names, L.R, L.ok, L.main, G, seed=seed, n_junk=n_junk)
        v = P.Variant(trial=f"HD000-{leg}", leg=L.name, tau=TAU_OF[leg], repr="W2", model="lgbm",
                      label="tail2", label_kind="tail", c_bps=L.main, selection="topk", k_target=10, prereg="Y",
                      scores=out["main"], controls={"fixed_epoch": out["fixed_epoch"], "junk": out["junk"], "scalars": out["scalars"]})
        res = P.evaluate(L, v, G, seed=seed)
        stage, flags = P.ladder_stage(res, L)
        results[leg] = (L, v, res, out)
        T = res["per_face"]["test"]
        main = f"net@{L.main:g}"
        g = lambda k_: [r[k_] for r in T]  # noqa: E731
        lines += [f"### {leg} — {L.name} (W2 {len(names)} features, tail q=2%, top-10; cost main {L.main:g})", "",
                  f"- TEST face net@{L.main:g} folds {np.round(g(main), 1).tolist()} med {P.med(g(main)):+.1f} Q1 {P.q1(g(main)):+.1f} | "
                  f"gross med {P.med(g('gross')):+.1f} | slip {P.med(g('net_slip')):+.1f} | minfee {P.med(g('net_minfee')):+.1f}",
                  f"- rank-IC med {P.med(g('rank_ic')):+.4f} (IR {P.med(g('ir')):+.3f}) | MI lb {P.med(g('mi_lb')):.4f} vs null95 {P.med([r['mi_null95'] - r['mi_null_mean'] for r in T]):.4f} | prec@10 {P.med(g('prec10')):.3f} | AUC {P.med(g('auc')):.3f} | ECE {P.med(g('ece')):.3f}",
                  f"- capital-neutral: ann {P.med(g('cn_ann')):+.2f}% Sharpe {P.med(g('cn_sharpe')):+.2f} maxDD {P.med(g('cn_maxdd')):+.2f}% | %days>0 {P.med(g('pct_days_pos')):.2f}",
                  f"- nulls: random-k p50 {P.med(g('randk_p50')):+.1f} p95 {P.med(g('randk_p95')):+.1f} | same-f abstain p95 {P.med(g('randabst_p95')):+.1f} | roll p95 {P.med(g('roll_p95')):+.1f} | 0050 24h {P.med(g('etf0050_24h')):+.1f}",
                  f"- controls: junk p95 IC {res['controls'].get('junk_p95_ic', np.nan):+.4f} net {res['controls'].get('junk_p95_net', np.nan):+.1f} | shuffle IC {out['scalars']['shuffle_ic']:+.4f} | poscontrol IC {out['scalars']['poscontrol_ic']:+.3f} | fixed-epoch net {res['controls'].get('fixed_epoch_net', np.nan):+.1f}",
                  f"- stability: unseen−seen {P.med(g('name_holdout_delta')):+.1f} | Study B Δ {P.med(g('studyb_delta')):+.1f} | inner-val net med {P.med([r[main] for r in res['per_face']['inner_val']]):+.1f}",
                  f"- diagnostics: vol20 rank {P.med(g('vol20_rank')):.3f} | amp30 rank {P.med(g('amp30_rank')):.3f} | f {P.med(g('f_daily')):.2f}/day | LU-entry {P.med(g('lu_entry_pct')):.4f} | best_iter {out['best_iter']}",
                  f"- ladder (design §6): {flags} → stage {stage}",
                  f"- feature gain top-8: " + ", ".join(f"{k} {v_:.1%}" for k, v_ in out["gain"].head(8).items()), "",
                  P.fold_table(res, L, "test"), "", P.fold_table(res, L, "inner_val"), "",
                  f"({time.time()-t0:.0f}s)", ""]
        row = P.tsv_row(res, L, decision="Keep", report_link="reports/hd_000.md" if leg in ("over", "intra") else "reports/hd_013.md",
                        ladder_stage=stage)
        tsv_rows.append(row)
        print("\n".join(lines[-14:-6]), flush=True)
    return lines, tsv_rows, results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reconcile", action="store_true")
    ap.add_argument("--anchor", action="store_true")
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--legs", default="over,intra", help="subset of over,intra,intra1000 (intra1000 = P4 tau 10:00 anchor; --anchor only)")
    ap.add_argument("--out", default=os.path.join(REPORTS, "hd_000_tables.md"))
    ap.add_argument("--no-tsv", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    idx, cols, cp, pools, F = load_features()
    G = Grading(idx)
    print(G.describe(), f"\nloaded {time.time()-t0:.0f}s", flush=True)
    lines = [f"# HD000 tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", ""]
    if a.reconcile:
        rl, ok = reconcile(idx, cols, cp, pools, F, G, tuple(a.legs.split(",")))
        lines += rl
        print("\n".join(rl), flush=True)
    if a.anchor:
        al, rows, results = anchor(idx, cols, cp, pools, F, G, a.junk, a.seed, tuple(a.legs.split(",")))
        lines += al
        if not a.no_tsv:
            for r in rows:
                P.append_tsv(r, TSV)
        pkl = os.path.join(DATAS, "tw_hd_000_scores.pkl")
        store = pickle.load(open(pkl, "rb")) if os.path.exists(pkl) else {}      # merge: keep the legs already anchored
        store.update({leg: {"main": res[3]["main"], "fixed_epoch": res[3]["fixed_epoch"], "gain": res[3]["gain"],
                            "scalars": res[3]["scalars"], "thetas": res[2]["thetas"]} for leg, res in results.items()})
        with open(pkl, "wb") as fh:
            pickle.dump(store, fh)
    os.makedirs(REPORTS, exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nwrote {a.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
