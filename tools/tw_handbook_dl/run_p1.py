"""P1 driver -- overnight leg, A layer, LightGBM x label (design.md §7 P1; frozen §3-§6).

    HD001  A (79 cols, tau 13:00) x tail q=2%        -- vs the W4 anchor: feature set is the one change
    HD002  A x 3-class {net>+38, |net|<=38, net<-38}  -- vs HD001: label only
    HD003  A x regression net (huber)                 -- vs HD001: label only
    HD004  A x multi-task (mu / p / sigma)            -- vs HD001: label only; score = p gated by mu/sigma > 0
    HD005  A+C x best P1 label                        -- vs the best of HD001-004: representation only

Every trial: 3 seeds (seed 0 carries the full control set: fixed_epoch / shuffle / positive control /
junk 20; seeds 1-2 main + fixed_epoch), the W4 anchor column from HD000, isotonic + theta on inner-val,
TEST-face panel (main), inner-val (secondary), pseudo-test read once, TSV row, tables markdown.

    nohup uv run --no-sync python -m tools.tw_handbook_dl.run_p1 --trial HD001 > logs/hd_001.log 2>&1 &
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

from tools.tw_tristate.common import md  # noqa: E402
from tools.tw_handbook_dl import panel as P  # noqa: E402
from tools.tw_handbook_dl.features_a import c_layer, out_path  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading  # noqa: E402
from tools.tw_handbook_dl.legs import build_leg, load_base  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import run_pseudo, run_variant, tail_label  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_stock_handbook_dl")
REPORTS = os.path.join(CAMP, "reports")
TSV = os.path.join(CAMP, "handbook_dl_results.tsv")
DATAS = os.path.join(PROJECT_ROOT, "Datas")
ANCHOR_PKL = os.path.join(DATAS, "tw_hd_000_scores.pkl")
LEG = "overnight"
TAU = "13:00"
SEEDS = (0, 1, 2)
TRIALS = {
    "HD001": dict(label="tail2", kind="tail", repr="A"),
    "HD002": dict(label="cls38", kind="cls", repr="A"),
    "HD003": dict(label="reg", kind="reg", repr="A"),
    "HD004": dict(label="multi", kind="multi", repr="A"),
    "HD005": dict(label="auto", kind=None, repr="A+C"),
}
LABEL_KIND = {"tail2": "tail", "cls38": "cls", "reg": "reg", "multi": "cls"}     # label_kind for the MI block


def scores_path(trial: str) -> str:
    return os.path.join(DATAS, f"tw_hd_{trial}_scores.pkl")


def best_p1_label() -> tuple[str, str]:
    """HD005 rule (pre-declared): among HD001-004, the highest TEST-face net@38.0 median with ladder stage >= 1
    (ties -> higher rank-IC).  Returns (label, source trial)."""
    t = pd.read_csv(TSV, sep="\t", dtype=str)
    t = t[t.trial.isin(["HD001", "HD002", "HD003", "HD004"])].copy()
    t["net"] = t.net_main_med.astype(float)
    t["ic"] = t.rank_ic_med.astype(float)
    t = t[t.ladder_stage.astype(str) >= "1"]
    if t.empty:
        raise SystemExit("no P1 trial passed stage 1 -> HD005 not defined; stop and report")
    r = t.sort_values(["net", "ic"], ascending=False).iloc[0]
    return r.label, r.trial


def combine_multi(cls_out: dict, reg_out: dict, sig_out: dict) -> dict:
    """Multi-task decision score: p = P(net > +c) from the class head, gated by mu/sigma > 0 (design §1);
    gated-out cells are pushed below every live cell (p - 1) so the IC population is unchanged."""
    def gate(p, mu, sg):
        ratio = mu / sg.abs().clip(lower=1.0)
        return p.where(ratio > 0, p - 1.0)
    out = {"main": [], "fixed_epoch": [], "junk": cls_out["junk"], "scalars": cls_out["scalars"],
           "best_iter": cls_out["best_iter"], "gain": cls_out["gain"]}
    for c, r, s in zip(cls_out["main"], reg_out["main"], sig_out["main"]):
        out["main"].append(P.FoldScores(c.k, gate(c.inner_val, r.inner_val, s.inner_val), gate(c.test, r.test, s.test), c.tail_y, c.n_epoch))
    for c, r, s in zip(cls_out["fixed_epoch"], reg_out["main"], sig_out["main"]):
        out["fixed_epoch"].append(P.FoldScores(c.k, gate(c.inner_val, r.inner_val, s.inner_val), gate(c.test, r.test, s.test), c.tail_y))
    return out


def run_trial(trial: str, n_junk: int = 20, seeds=SEEDS, skip_pseudo: bool = False) -> None:
    t0 = time.time()
    spec = TRIALS[trial]
    label, kind, repr_ = spec["label"], spec["kind"], spec["repr"]
    src = None
    if label == "auto":
        label, src = best_p1_label()
        kind = {"tail2": "tail", "cls38": "cls", "reg": "reg", "multi": "multi"}[label]
        print(f"[{trial}] best P1 label = {label} (from {src})", flush=True)
    idx, cols, cp, pools, _ = load_base()
    G = Grading(idx)
    L = build_leg(LEG, idx, cols, cp, pools)
    feats = pd.read_pickle(out_path(TAU))
    A = {k: v.astype(float) for k, v in feats["A"].items()}
    names = list(A)
    F = dict(A)
    if "C" in repr_:
        C = c_layer(A, L.ok, feats["industry"], names)
        F.update(C)
        names = names + list(C)
    ytail = tail_label(L.R, L.ok)
    print(f"[{trial}] leg {LEG} tau {TAU} repr {repr_} label {label} kind {kind} | features {len(names)} | "
          f"pool cells DEV {int(L.ok.loc[G.dev].sum().sum()):,}", flush=True)

    anchor = pickle.load(open(ANCHOR_PKL, "rb"))["over"]["main"]
    a_layer = None
    if src is not None and os.path.exists(scores_path(src)):
        a_layer = pickle.load(open(scores_path(src), "rb"))["main_by_seed"][0]

    results, outs = {}, {}
    for s in seeds:
        light = s != seeds[0]
        if kind == "multi":
            o_cls = run_variant("cls", F, names, L.R, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
            o_reg = run_variant("reg", F, names, L.R, L.ok, L.main, G, seed=s, n_junk=0, light=True, tail_for_prec=ytail)
            o_sig = run_variant("sigma", F, names, L.R, L.ok, L.main, G, seed=s, n_junk=0, light=True, tail_for_prec=ytail)
            out = combine_multi(o_cls, o_reg, o_sig)
        else:
            out = run_variant(kind, F, names, L.R, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
        outs[s] = out
        controls = {"fixed_epoch": out["fixed_epoch"], "w4_anchor": anchor}
        if not light:
            controls["junk"] = out["junk"]
            controls["scalars"] = out["scalars"]
            if a_layer is not None:
                controls["a_layer"] = a_layer
        v = P.Variant(trial=trial, leg=LEG, tau=TAU, repr=repr_, model="lgbm", label=label, label_kind=LABEL_KIND[label],
                      c_bps=L.main, selection="theta", k_target=L.k_max, prereg="Y", scores=out["main"], controls=controls)
        results[s] = P.evaluate(L, v, G, seed=s)
        m = P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]])
        print(f"[{trial}] seed {s}: TEST net@{L.main:g} med {m:+.1f} | rank-IC {P.med([r['rank_ic'] for r in results[s]['per_face']['test']]):+.4f} "
              f"| f {P.med([r['f_daily'] for r in results[s]['per_face']['test']]):.2f} ({time.time()-t0:.0f}s)", flush=True)

    # reported panel = the seed whose TEST net@main is the median of the three (min/max -> seed_spread)
    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    res = results[s_med]
    v = res["variant"]
    v.seed_nets = [nets[s] for s in seeds]
    # controls from seed 0 (junk / scalars / a_layer) attached to the reported panel
    res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
    stage, flags = P.ladder_stage(res, L)

    # top-k 10 view (no abstention) -- strict single-variable comparison with the W4 anchor recipe
    v_topk = P.Variant(**{**v.__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
    res_topk = P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))
    topk_net = P.med([r[f"net@{L.main:g}"] for r in res_topk["per_face"]["test"]])

    # pseudo-test: one read
    pseudo = None
    if not skip_pseudo:
        if kind == "multi":
            sv_c, sp_c, vd = run_pseudo("cls", F, names, L.R, L.ok, L.main, G, seed=seeds[0])
            sv_r, sp_r, _ = run_pseudo("reg", F, names, L.R, L.ok, L.main, G, seed=seeds[0])
            sv_s, sp_s, _ = run_pseudo("sigma", F, names, L.R, L.ok, L.main, G, seed=seeds[0])
            g_ = lambda p, mu, sg: p.where(mu / sg.abs().clip(lower=1.0) > 0, p - 1.0)  # noqa: E731
            sv, sp = g_(sv_c, sv_r, sv_s), g_(sp_c, sp_r, sp_s)
        else:
            sv, sp, vd = run_pseudo(kind, F, names, L.R, L.ok, L.main, G, seed=seeds[0])
        pseudo = P.eval_pseudo(L, v, sv, sp, vd, G, seed=seeds[0])
    T = res["per_face"]["test"]
    main = f"net@{L.main:g}"
    test_med = P.med([r[main] for r in T])
    pseudo_sign = "-" if pseudo is None else (("same" if np.sign(pseudo[main]) == np.sign(test_med) else "flip") + f"({pseudo[main]:+.1f})")

    # decision proposal (final decision written in the report by the researcher)
    row = P.tsv_row(res, L, decision="TBD", report_link=f"reports/hd_{trial[2:]}.md", ladder_stage=stage, pseudo_sign=pseudo_sign)
    P.append_tsv(row, TSV)
    pickle.dump({"main_by_seed": {s: outs[s]["main"] for s in seeds}, "fixed_epoch": outs[seeds[0]]["fixed_epoch"],
                 "gain": outs[seeds[0]]["gain"], "scalars": outs[seeds[0]].get("scalars", {}), "thetas": res["thetas"],
                 "seed_nets": nets, "reported_seed": s_med, "label": label, "kind": kind, "repr": repr_, "names": names,
                 "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                open(scores_path(trial), "wb"))

    # tables markdown
    g = lambda k_: [r[k_] for r in T]  # noqa: E731
    ctl = res["controls"]
    rel = pd.concat([r["reliability"].assign(fold=r["fold"]) for r in T if len(r["reliability"])])
    rel_tab = rel.groupby("bin").apply(lambda d: pd.Series({"n": int(d.n.sum()), "p_hat": float(np.average(d.p_hat, weights=d.n)),
                                                             "realised": float(np.average(d.realised, weights=d.n))})).reset_index()
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"## {trial} — {LEG} τ={TAU} repr={repr_} label={label} ({len(names)} features; reported seed {s_med}; seeds net@{L.main:g} {[round(nets[s], 1) for s in seeds]})", "",
             f"- TEST face net@{L.main:g} folds {np.round(g(main), 1).tolist()} med **{test_med:+.1f}** Q1 {P.q1(g(main)):+.1f} | gross {P.med(g('gross')):+.1f} | @58.5 {P.med(g('net@58.5')):+.1f} | @47.1 {P.med(g('net@47.1')):+.1f} | slip {P.med(g('net_slip')):+.1f} | minfee {P.med(g('net_minfee')):+.1f} | top-10 (no abstention) {topk_net:+.1f}",
             f"- rank-IC med {P.med(g('rank_ic')):+.4f} Q1 {P.q1(g('rank_ic')):+.4f} (IR {P.med(g('ir')):+.3f}) | MI lb {P.med(g('mi_lb')):.4f} vs null95 {P.med([r['mi_null95'] - r['mi_null_mean'] for r in T]):.4f} | prec@10 {P.med(g('prec10')):.3f} | AUC {P.med(g('auc')):.3f} | ECE {P.med(g('ece')):.3f}",
             f"- abstention: θ {np.round(res['thetas'], 3).tolist()} | f {P.med(g('f_daily')):.2f}/day | actions {sum(g('n_actions'))} | win {P.med(g('win_rate')):.3f}",
             f"- capital-neutral: ann {P.med(g('cn_ann')):+.2f}% Sharpe {P.med(g('cn_sharpe')):+.2f} maxDD {P.med(g('cn_maxdd')):+.2f}% | %days>0 {P.med(g('pct_days_pos')):.2f} | years {'/'.join(r['years_sign'] for r in T)}",
             f"- nulls: random-k p50 {P.med(g('randk_p50')):+.1f} p95 {P.med(g('randk_p95')):+.1f} | same-f abstain p95 {P.med(g('randabst_p95')):+.1f} (Sharpe p95 {P.med(g('randabst_sharpe_p95')):+.2f}) | roll p95 {P.med(g('roll_p95')):+.1f} | 0050 24h {P.med(g('etf0050_24h')):+.1f}",
             f"- controls: junk p95 IC {ctl.get('junk_p95_ic', np.nan):+.4f} net {ctl.get('junk_p95_net', np.nan):+.1f} | shuffle IC {ctl.get('shuffle_ic', np.nan):+.4f} | poscontrol IC {ctl.get('poscontrol_ic', np.nan):+.3f} | fixed-epoch net {ctl.get('fixed_epoch_net', np.nan):+.1f} | **W4 anchor net {ctl.get('w4_anchor_net', np.nan):+.1f} (IC {ctl.get('w4_anchor_ic', np.nan):+.4f})**"
             + (f" | A-layer ({src}) net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f}" if a_layer is not None else ""),
             f"- stability: unseen−seen {P.med(g('name_holdout_delta')):+.1f} | Study B Δ {P.med(g('studyb_delta')):+.1f} (actions {sum(r['n_studyb_actions'] for r in T)}) | inner-val net med {P.med([r[main] for r in res['per_face']['inner_val']]):+.1f} | pseudo-test {pseudo_sign}",
             f"- diagnostics: vol20 rank {P.med(g('vol20_rank')):.3f} | amp30 rank {P.med(g('amp30_rank')):.3f} | LU-entry {P.med(g('lu_entry_pct')):.4f} | best_iter {outs[seeds[0]]['best_iter']}",
             f"- ladder (design §6): {flags} → stage {stage}",
             f"- feature gain top-15: " + ", ".join(f"{k} {v_:.1%}" for k, v_ in outs[seeds[0]]["gain"].head(15).items()), "",
             P.fold_table(res, L, "test"), "", P.fold_table(res, L, "inner_val"), "",
             "### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)", "", md(rel_tab.round(4)), ""]
    if pseudo is not None:
        lines += ["### pseudo-test 2025-01-02..2026-08-06 (read once)", "",
                  f"- net@{L.main:g} {pseudo[main]:+.1f} | gross {pseudo['gross']:+.1f} | slip {pseudo['net_slip']:+.1f} | rank-IC {pseudo['rank_ic']:+.4f} | f {pseudo['f_daily']:.2f} | "
                  f"random-k p50 {pseudo['randk_p50']:+.1f} p95 {pseudo['randk_p95']:+.1f} | same-f p95 {pseudo['randabst_p95']:+.1f} | cn Sharpe {pseudo['cn_sharpe']:+.2f} | vol20 rank {pseudo['vol20_rank']:.3f} | 0050 24h {pseudo['etf0050_24h']:+.1f} | years {pseudo['years_sign']}", ""]
    lines += ["### per-seed TEST net@main", "", md(pd.DataFrame([{"seed": s, f"net@{L.main:g}": round(nets[s], 1)} for s in seeds])), "",
              f"({time.time()-t0:.0f}s)"]
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, f"hd_{trial[2:]}_tables.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[2:14]), flush=True)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV row appended (decision TBD)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True, choices=list(TRIALS))
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--skip-pseudo", action="store_true")
    a = ap.parse_args()
    run_trial(a.trial, a.junk, tuple(int(s) for s in a.seeds.split(",")), a.skip_pseudo)


if __name__ == "__main__":
    main()
