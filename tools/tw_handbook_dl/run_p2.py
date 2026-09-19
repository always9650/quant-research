"""P2 driver -- overnight leg, B layer (A+B), sequence encoders x cls38 (design.md §7 P2; frozen §3-§6).

    HD006  A+B, TCN          (4 blocks x 64 ch, kernel 3, dilation 1/2/4/8)
    HD007  A+B, Transformer  (2 layers, d=64, 4 heads, learned positional)
    HD008  A+B, GRU          (1 layer, hidden 64)

Single change vs HD002: the B-layer path sequence is added (label cls38, A layer 79 cols, theta abstention,
K_max 10 all unchanged).  Every trial: 3 seeds (seed 0 carries fixed_epoch / shuffle / positive control /
junk 20 = sequences permuted within day; seeds 1-2 main + fixed_epoch), the W4 anchor column from HD000,
the A-layer column = HD002 (reported seed), isotonic + theta on inner-val, TEST-face panel (main),
inner-val (secondary), pseudo-test read once, TSV row, tables markdown.

    # smoke: 1 fold x 1 seed x 2 epochs x 1 junk draw -> timing estimate only (nothing written)
    uv run --no-sync python -m tools.tw_handbook_dl.run_p2 --trial HD006 --smoke
    nohup uv run --no-sync python -m tools.tw_handbook_dl.run_p2 --trial HD006 > logs/hd_006.log 2>&1 &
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
from tools.tw_handbook_dl.features_a import out_path  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading  # noqa: E402
from tools.tw_handbook_dl.legs import build_leg, load_base  # noqa: E402
from tools.tw_handbook_dl.run_p1 import ANCHOR_PKL, LEG, REPORTS, SEEDS, TAU, TSV, scores_path  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import tail_label  # noqa: E402
from tools.tw_handbook_dl.train_seq import MAX_EPOCHS, Rows, run_pseudo_seq, run_variant_seq  # noqa: E402

TRIALS = {
    "HD006": dict(model="tcn"),
    "HD007": dict(model="transformer"),
    "HD008": dict(model="gru"),
    "HD007b": dict(model="mlp", prereg="N", repr="A"),      # non-preregistered: A-only NN readout (HD007 head, no sequence) -> readout vs path
}
LABEL, KIND, REPR = "cls38", "cls", "A+B"
A_REF = "HD002"                      # stage-2 A-layer reference (hd_005.md §5)


def run_trial(trial: str, n_junk: int = 20, seeds=SEEDS, skip_pseudo: bool = False, smoke: bool = False) -> None:
    t0 = time.time()
    model = TRIALS[trial]["model"]
    prereg = TRIALS[trial].get("prereg", "Y")
    repr_ = TRIALS[trial].get("repr", REPR)
    if model == "mlp" and n_junk:
        n_junk = 0                                # the sequence is unused: the junk arm would equal the main arm
    idx, cols, cp, pools, _ = load_base()
    G = Grading(idx)
    L = build_leg(LEG, idx, cols, cp, pools)
    feats = pd.read_pickle(out_path(TAU))
    A = {k: v.astype(float) for k, v in feats["A"].items()}
    names = list(A)
    ytail = tail_label(L.R, L.ok)
    D = Rows(TAU, A, names, L.R, L.ok, L.main, G)
    print(f"[{trial}] leg {LEG} tau {TAU} repr {repr_} model {model} label {LABEL} | A features {len(names)} | "
          f"seq {tuple(D.X.shape[1:])} | pool cells DEV {int(L.ok.loc[G.dev].sum().sum()):,}", flush=True)

    if smoke:                 # timing only: 1 fold, 1 seed, 2 epochs, 1 junk draw
        ts = time.time()
        out = run_variant_seq(model, D, L.R, L.ok, L.main, G, seed=seeds[0], n_junk=1, light=False, tail_for_prec=ytail,
                              max_epochs=2, folds=G.folds[:1])
        el = time.time() - ts
        fs = out["main"][0]
        v = P.Variant(trial=trial, leg=LEG, tau=TAU, repr=repr_, model=model, label=LABEL, label_kind=KIND, c_bps=L.main,
                      selection="theta", k_target=L.k_max, scores=[fs], controls={})
        res = P.evaluate(L, v, G, seed=0)
        r = res["per_face"]["test"][0]
        print(f"[{trial}] smoke fold 1 (2 epochs): TEST net@{L.main:g} {r[f'net@{L.main:g}']:+.1f} rank-IC {r['rank_ic']:+.4f} f {r['f_daily']:.2f} | "
              f"contrib {out['contrib'].round(4).to_dict('records')[0]} | {el:.0f}s", flush=True)
        # estimate: runs per fold at full length = main(ES<=30 + refit) + fixed(10+10) + shuffle(<=30) + poscontrol(10) + junk 20x(<=30)
        # the smoke fold ran 2 + 2 + 10 + 10 + 2 + 10 + 2 (junk) = 38 epochs of inner-train-sized work (TRAIN ~1.4x)
        per_epoch = el / 38.0
        full_seed0 = per_epoch * (30 + 30 * 1.4 + 10 + 10 * 1.4 + 30 + 10 + 20 * 30) * 4
        light = per_epoch * (30 + 30 * 1.4 + 10 + 10 * 1.4) * 4
        pseudo = per_epoch * (30 + 30 * 1.6)
        print(f"[{trial}] estimate (upper bound, every ES run at 30 epochs): per-epoch {per_epoch:.1f}s | seed 0 {full_seed0/60:.0f} min "
              f"| seeds 1-2 {2*light/60:.0f} min | pseudo {pseudo/60:.0f} min | total ~{(full_seed0+2*light+pseudo)/60:.0f} min", flush=True)
        return

    anchor = pickle.load(open(ANCHOR_PKL, "rb"))["over"]["main"]
    a_ref = pickle.load(open(scores_path(A_REF), "rb"))
    a_layer = a_ref["main_by_seed"][a_ref["reported_seed"]]

    results, outs = {}, {}
    for s in seeds:
        light = s != seeds[0]
        out = run_variant_seq(model, D, L.R, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
        outs[s] = out
        controls = {"fixed_epoch": out["fixed_epoch"], "w4_anchor": anchor, "a_layer": a_layer}
        if not light:
            controls["junk"] = out["junk"]
            controls["scalars"] = out["scalars"]
        v = P.Variant(trial=trial, leg=LEG, tau=TAU, repr=repr_, model=model, label=LABEL, label_kind=KIND,
                      c_bps=L.main, selection="theta", k_target=L.k_max, prereg=prereg, scores=out["main"], controls=controls)
        results[s] = P.evaluate(L, v, G, seed=s)
        m = P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]])
        print(f"[{trial}] seed {s}: TEST net@{L.main:g} med {m:+.1f} | rank-IC {P.med([r['rank_ic'] for r in results[s]['per_face']['test']]):+.4f} "
              f"| f {P.med([r['f_daily'] for r in results[s]['per_face']['test']]):.2f} | best_epoch {out['best_iter']} ({time.time()-t0:.0f}s)", flush=True)

    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    res = results[s_med]
    v = res["variant"]
    v.seed_nets = [nets[s] for s in seeds]
    res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
    stage, flags = P.ladder_stage(res, L)

    v_topk = P.Variant(**{**v.__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
    res_topk = P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))
    topk_net = P.med([r[f"net@{L.main:g}"] for r in res_topk["per_face"]["test"]])

    pseudo = None
    if not skip_pseudo:
        sv, sp, vd = run_pseudo_seq(model, D, L.R, L.ok, L.main, G, seed=seeds[0])
        pseudo = P.eval_pseudo(L, v, sv, sp, vd, G, seed=seeds[0])
    T = res["per_face"]["test"]
    main = f"net@{L.main:g}"
    test_med = P.med([r[main] for r in T])
    pseudo_sign = "-" if pseudo is None else (("same" if np.sign(pseudo[main]) == np.sign(test_med) else "flip") + f"({pseudo[main]:+.1f})")

    row = P.tsv_row(res, L, decision="TBD", report_link=f"reports/hd_{trial[2:]}.md", ladder_stage=stage, pseudo_sign=pseudo_sign)
    P.append_tsv(row, TSV)
    pickle.dump({"main_by_seed": {s: outs[s]["main"] for s in seeds}, "fixed_epoch": outs[seeds[0]]["fixed_epoch"],
                 "gain": outs[seeds[0]]["gain"], "contrib": {s: outs[s]["contrib"] for s in seeds},
                 "curves": {s: outs[s]["curves"] for s in seeds}, "best_iter": {s: outs[s]["best_iter"] for s in seeds},
                 "scalars": outs[seeds[0]].get("scalars", {}), "thetas": res["thetas"], "timing": {s: outs[s]["timing"] for s in seeds},
                 "seed_nets": nets, "reported_seed": s_med, "label": LABEL, "kind": KIND, "repr": repr_, "model": model, "names": names,
                 "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                open(scores_path(trial), "wb"))

    # stage-2 comparison vs the A-layer reference row (rank-IC / IR / net@main medians, Q1) straight from the TSV
    ref = pd.read_csv(TSV, sep="\t", dtype=str)
    ref = ref[ref.trial == A_REF].iloc[-1]
    g = lambda k_: [r[k_] for r in T]  # noqa: E731
    cmp = {"rank_ic": (P.med(g("rank_ic")), float(ref.rank_ic_med)), "ir": (P.med(g("ir")), float(ref.ir_med)),
           "net_med": (test_med, float(ref.net_main_med)), "net_q1": (P.q1(g(main)), float(ref.net_main_q1)),
           "cn_sharpe": (P.med(g("cn_sharpe")), float(ref.cn_sharpe)), "top10_net": (topk_net, np.nan),
           "vol20_rank": (P.med(g("vol20_rank")), float(ref.vol20_rank))}
    s2 = all(cmp[k][0] > cmp[k][1] for k in ("rank_ic", "ir", "net_med")) and cmp["net_q1"][0] >= cmp["net_q1"][1]
    ctl = res["controls"]
    contrib = outs[seeds[0]]["contrib"]
    rel = pd.concat([r["reliability"].assign(fold=r["fold"]) for r in T if len(r["reliability"])])
    rel_tab = rel.groupby("bin").apply(lambda d: pd.Series({"n": int(d.n.sum()), "p_hat": float(np.average(d.p_hat, weights=d.n)),
                                                             "realised": float(np.average(d.realised, weights=d.n))})).reset_index()
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"## {trial} — {LEG} τ={TAU} repr={repr_} model={model} label={LABEL} ({len(names)} A features + seq {tuple(D.X.shape[1:])}; reported seed {s_med}; seeds net@{L.main:g} {[round(nets[s], 1) for s in seeds]})", "",
             f"- TEST face net@{L.main:g} folds {np.round(g(main), 1).tolist()} med **{test_med:+.1f}** Q1 {P.q1(g(main)):+.1f} | gross {P.med(g('gross')):+.1f} | @58.5 {P.med(g('net@58.5')):+.1f} | @47.1 {P.med(g('net@47.1')):+.1f} | slip {P.med(g('net_slip')):+.1f} | minfee {P.med(g('net_minfee')):+.1f} | top-10 (no abstention) {topk_net:+.1f}",
             f"- rank-IC med {P.med(g('rank_ic')):+.4f} Q1 {P.q1(g('rank_ic')):+.4f} (IR {P.med(g('ir')):+.3f}) | MI lb {P.med(g('mi_lb')):.4f} vs null95 {P.med([r['mi_null95'] - r['mi_null_mean'] for r in T]):.4f} | prec@10 {P.med(g('prec10')):.3f} | AUC {P.med(g('auc')):.3f} | ECE {P.med(g('ece')):.3f}",
             f"- abstention: θ {np.round(res['thetas'], 3).tolist()} | f {P.med(g('f_daily')):.2f}/day | actions {sum(g('n_actions'))} | win {P.med(g('win_rate')):.3f}",
             f"- capital-neutral: ann {P.med(g('cn_ann')):+.2f}% Sharpe {P.med(g('cn_sharpe')):+.2f} maxDD {P.med(g('cn_maxdd')):+.2f}% | %days>0 {P.med(g('pct_days_pos')):.2f} | years {'/'.join(r['years_sign'] for r in T)}",
             f"- nulls: random-k p50 {P.med(g('randk_p50')):+.1f} p95 {P.med(g('randk_p95')):+.1f} | same-f abstain p95 {P.med(g('randabst_p95')):+.1f} (Sharpe p95 {P.med(g('randabst_sharpe_p95')):+.2f}) | roll p95 {P.med(g('roll_p95')):+.1f} | 0050 24h {P.med(g('etf0050_24h')):+.1f}",
             f"- controls: junk (seq permuted within day) p95 IC {ctl.get('junk_p95_ic', np.nan):+.4f} net {ctl.get('junk_p95_net', np.nan):+.1f} | shuffle IC {ctl.get('shuffle_ic', np.nan):+.4f} | poscontrol IC {ctl.get('poscontrol_ic', np.nan):+.3f} | fixed-epoch net {ctl.get('fixed_epoch_net', np.nan):+.1f} | **A-layer ({A_REF}) net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f}** | W4 anchor net {ctl.get('w4_anchor_net', np.nan):+.1f} (IC {ctl.get('w4_anchor_ic', np.nan):+.4f})",
             f"- stability: unseen−seen {P.med(g('name_holdout_delta')):+.1f} | Study B Δ {P.med(g('studyb_delta')):+.1f} (actions {sum(r['n_studyb_actions'] for r in T)}) | inner-val net med {P.med([r[main] for r in res['per_face']['inner_val']]):+.1f} | pseudo-test {pseudo_sign}",
             f"- diagnostics: vol20 rank {P.med(g('vol20_rank')):.3f} | amp30 rank {P.med(g('amp30_rank')):.3f} | LU-entry {P.med(g('lu_entry_pct')):.4f} | best_epoch per seed {[outs[s]['best_iter'] for s in seeds]} | fold seconds (seed 0) {[round(outs[seeds[0]]['timing'][k]) for k in sorted(outs[seeds[0]]['timing'])]}",
             f"- ladder (design §6): {flags} → stage {stage}",
             f"- **stage 2 vs {A_REF}** (TEST medians; B wins iff rank-IC, IR, net@{L.main:g} all higher and Q1 not lower): "
             + " | ".join(f"{k} {a:+.4f} vs {b:+.4f}" if k in ("rank_ic",) else f"{k} {a:+.2f} vs {b:+.2f}" for k, (a, b) in cmp.items())
             + f" → **{'B wins' if s2 else 'B does not win'}**",
             f"- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): " + ", ".join(f"{k} {contrib[k].median():+.4f}" for k in contrib.columns),
             "", P.fold_table(res, L, "test"), "", P.fold_table(res, L, "inner_val"), "",
             "### contribution block (inner-val rank-IC per fold, seed 0)", "", md(contrib.assign(fold=[1, 2, 3, 4][:len(contrib)]).round(4)), "",
             "### early-stopping curves (inner-val weighted CE per epoch, seed 0)", "",
             md(pd.DataFrame({f"fold {k+1}": pd.Series(c) for k, c in enumerate(outs[seeds[0]]["curves"])}).round(4).rename_axis("epoch-1").reset_index()), "",
             "### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)", "", md(rel_tab.round(4)), ""]
    if pseudo is not None:
        lines += ["### pseudo-test 2025-01-02..2026-08-06 (read once)", "",
                  f"- net@{L.main:g} {pseudo[main]:+.1f} | gross {pseudo['gross']:+.1f} | slip {pseudo['net_slip']:+.1f} | rank-IC {pseudo['rank_ic']:+.4f} | f {pseudo['f_daily']:.2f} | "
                  f"random-k p50 {pseudo['randk_p50']:+.1f} p95 {pseudo['randk_p95']:+.1f} | same-f p95 {pseudo['randabst_p95']:+.1f} | cn Sharpe {pseudo['cn_sharpe']:+.2f} | vol20 rank {pseudo['vol20_rank']:.3f} | 0050 24h {pseudo['etf0050_24h']:+.1f} | years {pseudo['years_sign']}", ""]
    lines += ["### per-seed TEST net@main", "", md(pd.DataFrame([{"seed": s, f"net@{L.main:g}": round(nets[s], 1), "best_epoch": str(outs[s]["best_iter"])} for s in seeds])), "",
              f"({time.time()-t0:.0f}s)"]
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, f"hd_{trial[2:]}_tables.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[2:16]), flush=True)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV row appended (decision TBD)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True, choices=list(TRIALS))
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--skip-pseudo", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 fold x 1 seed x 2 epochs x 1 junk draw; prints a timing estimate, writes nothing")
    a = ap.parse_args()
    run_trial(a.trial, a.junk, tuple(int(s) for s in a.seeds.split(",")), a.skip_pseudo, a.smoke)


if __name__ == "__main__":
    main()
