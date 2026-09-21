"""P3 driver -- overnight leg monetisation around the P1 reference HD002 (design.md §7 P3; frozen §3-§6).

    HD009  target frequency f in {5, 20}/day (theta inversion target; K_max stays 10)   -- HD002 scores re-evaluated,
           no retraining (the model is unchanged; only the abstention rule moves)          -> rows HD009-f5 / HD009-f20
    HD010  exit window c02 (sell vwap 09:15-09:30 of t+1 instead of 09:01-09:15)          -- leg `overnight_c02`,
           A x cls38 LightGBM retrained on the c02 label (single change vs HD002 = exit)
    HD011  slippage inside the label: net_label = R - slip - 38 bps                         -- same leg as HD002,
           retrained (single change vs HD002 = label includes the W4 slippage model)

Every retrained trial carries the full control set (3 seeds; seed 0: fixed_epoch / shuffle / positive control /
junk 20), the W4 anchor, the A-layer column = HD002 scores evaluated on the trial's leg, pseudo-test read once.
HD009 inherits HD002's model-side arms (identical model) and re-runs only the pseudo-test model (one fit).

    --audit   P3 audits on the HD002 action subset: min-fee line vs lot size {1, 3, 10}; buyability
              (entry VWAP distance to limit-up in ticks; share within 1 tick / 1 %).

    nohup uv run --no-sync python -m tools.tw_handbook_dl.run_p3 --trial HD010 > logs/hd_010.log 2>&1 &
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

from tools.tw_tristate.common import limit_up, md, prev_close_panel, tick_size  # noqa: E402
from tools.tw_handbook_dl import panel as P  # noqa: E402
from tools.tw_handbook_dl.features_a import out_path  # noqa: E402
from tools.tw_handbook_dl.folds_hd import Grading  # noqa: E402
from tools.tw_handbook_dl.legs import build_leg, load_base  # noqa: E402
from tools.tw_handbook_dl.run_p1 import ANCHOR_PKL, REPORTS, SEEDS, TAU, TSV, scores_path  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import run_pseudo, run_variant, tail_label  # noqa: E402

A_REF = "HD002"
LABEL, KIND, REPR = "cls38", "cls", "A"
TRIALS = {
    "HD009": dict(mode="reeval", leg="overnight", targets=(5, 20)),
    "HD010": dict(mode="train", leg="overnight_c02", label_slip=False),
    "HD011": dict(mode="train", leg="overnight", label_slip=True),
}
LOTS = (1, 3, 10)


def _load(leg_name: str):
    idx, cols, cp, pools, _ = load_base()
    G = Grading(idx)
    L = build_leg(leg_name, idx, cols, cp, pools)
    feats = pd.read_pickle(out_path(TAU))
    A = {k: v.astype(float) for k, v in feats["A"].items()}
    return idx, cols, cp, pools, G, L, A


def _tsv_ref(trial: str) -> pd.Series:
    t = pd.read_csv(TSV, sep="\t", dtype=str)
    return t[t.trial == trial].iloc[-1]


def _stats_lines(trial: str, res: dict, L: P.Leg, G: Grading, nets: dict, seeds, s_med, topk_net: float, pseudo, pseudo_sign: str,
                 stage: str, flags: dict, extra: list[str], names_n: int, label_note: str) -> list[str]:
    T = res["per_face"]["test"]
    v = res["variant"]
    main = f"net@{L.main:g}"
    g = lambda k_: [r[k_] for r in T]  # noqa: E731
    ctl = res["controls"]
    test_med = P.med(g(main))
    rel = pd.concat([r["reliability"].assign(fold=r["fold"]) for r in T if len(r["reliability"])])
    rel_tab = rel.groupby("bin").apply(lambda d: pd.Series({"n": int(d.n.sum()), "p_hat": float(np.average(d.p_hat, weights=d.n)),
                                                             "realised": float(np.average(d.realised, weights=d.n))})).reset_index()
    lines = [f"## {v.trial} — {L.name} τ={TAU} repr={v.repr} label={v.label} k_target={v.k_target} {label_note} ({names_n} features; reported seed {s_med}; seeds net@{L.main:g} {[round(nets[s], 1) for s in seeds]})", "",
             f"- TEST face net@{L.main:g} folds {np.round(g(main), 1).tolist()} med **{test_med:+.1f}** Q1 {P.q1(g(main)):+.1f} | gross {P.med(g('gross')):+.1f} | @58.5 {P.med(g('net@58.5')):+.1f} | @47.1 {P.med(g('net@47.1')):+.1f} | **slip {P.med(g('net_slip')):+.1f}** | minfee {P.med(g('net_minfee')):+.1f} | top-10 (no abstention) {topk_net:+.1f}",
             f"- rank-IC med {P.med(g('rank_ic')):+.4f} Q1 {P.q1(g('rank_ic')):+.4f} (IR {P.med(g('ir')):+.3f}) | MI lb {P.med(g('mi_lb')):.4f} vs null95 {P.med([r['mi_null95'] - r['mi_null_mean'] for r in T]):.4f} | prec@10 {P.med(g('prec10')):.3f} | AUC {P.med(g('auc')):.3f} | ECE {P.med(g('ece')):.3f}",
             f"- abstention: θ {np.round(res['thetas'], 3).tolist()} | f {P.med(g('f_daily')):.2f}/day (folds {np.round(g('f_daily'), 2).tolist()}) | actions {sum(g('n_actions'))} | win {P.med(g('win_rate')):.3f}",
             f"- capital-neutral (K_max {L.k_max}): ann {P.med(g('cn_ann')):+.2f}% Sharpe {P.med(g('cn_sharpe')):+.2f} maxDD {P.med(g('cn_maxdd')):+.2f}% | %days>0 {P.med(g('pct_days_pos')):.2f} | years {'/'.join(r['years_sign'] for r in T)}",
             f"- nulls: random-k p50 {P.med(g('randk_p50')):+.1f} p95 {P.med(g('randk_p95')):+.1f} | same-f abstain p95 {P.med(g('randabst_p95')):+.1f} (Sharpe p95 {P.med(g('randabst_sharpe_p95')):+.2f}) | roll p95 {P.med(g('roll_p95')):+.1f} | 0050 24h {P.med(g('etf0050_24h')):+.1f}",
             f"- controls: junk p95 IC {ctl.get('junk_p95_ic', np.nan):+.4f} net {ctl.get('junk_p95_net', np.nan):+.1f} | shuffle IC {ctl.get('shuffle_ic', np.nan):+.4f} | poscontrol IC {ctl.get('poscontrol_ic', np.nan):+.3f} | fixed-epoch net {ctl.get('fixed_epoch_net', np.nan):+.1f} | A-layer ({A_REF} scores on this leg) net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f} | W4 anchor net {ctl.get('w4_anchor_net', np.nan):+.1f} (IC {ctl.get('w4_anchor_ic', np.nan):+.4f})",
             f"- stability: unseen−seen {P.med(g('name_holdout_delta')):+.1f} | Study B Δ {P.med(g('studyb_delta')):+.1f} (actions {sum(r['n_studyb_actions'] for r in T)}) | inner-val net med {P.med([r[main] for r in res['per_face']['inner_val']]):+.1f} | pseudo-test {pseudo_sign}",
             f"- diagnostics: vol20 rank {P.med(g('vol20_rank')):.3f} | amp30 rank {P.med(g('amp30_rank')):.3f} | LU-entry {P.med(g('lu_entry_pct')):.4f} | hold_min {L.hold_min:g}",
             f"- ladder (design §6): {flags} → stage {stage}"] + extra + [
             "", P.fold_table(res, L, "test"), "", P.fold_table(res, L, "inner_val"), "",
             "### reliability (TEST, pooled over folds; p̂ = isotonic(score) fitted on inner-val)", "", md(rel_tab.round(4)), ""]
    if pseudo is not None:
        lines += ["### pseudo-test 2025-01-02..2026-08-06 (read once)", "",
                  f"- net@{L.main:g} {pseudo[main]:+.1f} | gross {pseudo['gross']:+.1f} | slip {pseudo['net_slip']:+.1f} | rank-IC {pseudo['rank_ic']:+.4f} | f {pseudo['f_daily']:.2f} | "
                  f"random-k p50 {pseudo['randk_p50']:+.1f} p95 {pseudo['randk_p95']:+.1f} | same-f p95 {pseudo['randabst_p95']:+.1f} | cn Sharpe {pseudo['cn_sharpe']:+.2f} | vol20 rank {pseudo['vol20_rank']:.3f} | 0050 24h {pseudo['etf0050_24h']:+.1f} | years {pseudo['years_sign']}", ""]
    lines += ["### per-seed TEST net@main", "", md(pd.DataFrame([{"seed": s, f"net@{L.main:g}": round(nets[s], 1)} for s in seeds])), ""]
    return lines


def _write_tables(trial: str, lines: list[str]) -> None:
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, f"hd_{trial[2:]}_tables.md"), "w") as fh:
        fh.write("\n".join(lines))


# ── HD009: re-evaluate HD002 at f = 5 / 20 ─────────────────────────────────
def run_hd009(trial: str, spec: dict, skip_pseudo: bool) -> None:
    t0 = time.time()
    idx, cols, cp, pools, G, L, A = _load(spec["leg"])
    names = list(A)
    src = pickle.load(open(scores_path(A_REF), "rb"))
    ref = _tsv_ref(A_REF)
    anchor = pickle.load(open(ANCHOR_PKL, "rb"))["over"]["main"]
    inherited = {"junk_p95_ic": float(ref.junk_p95_ic), "junk_p95_net": float(ref.junk_p95_net), **src["scalars"]}
    print(f"[{trial}] re-evaluating {A_REF} scores (label {src['label']}, seeds {list(src['main_by_seed'])}) at k_target {spec['targets']}; "
          f"model-side arms inherited from {A_REF}: {inherited}", flush=True)
    # pseudo model: one fit (seed 0), scored once, evaluated at each target
    sv = sp = vd = None
    if not skip_pseudo:
        sv, sp, vd = run_pseudo("cls", A, names, L.R, L.ok, L.main, G, seed=SEEDS[0])
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"> {A_REF} scores re-evaluated with the theta target f ∈ {spec['targets']} (K_max {L.k_max} unchanged); model-side arms inherited from {A_REF}.", ""]
    for f_t in spec["targets"]:
        name = f"{trial}-f{f_t}"
        results = {}
        for s in SEEDS:
            controls = {"w4_anchor": anchor, "scalars": inherited}
            if s == SEEDS[0]:
                controls["fixed_epoch"] = src["fixed_epoch"]
            v = P.Variant(trial=name, leg=L.name, tau=TAU, repr=REPR, model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                          selection="theta", k_target=f_t, prereg="Y", scores=src["main_by_seed"][s], controls=controls)
            results[s] = P.evaluate(L, v, G, seed=s)
        nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in SEEDS}
        s_med = sorted(SEEDS, key=lambda s: nets[s])[len(SEEDS) // 2]
        res = results[s_med]
        v = res["variant"]
        v.seed_nets = [nets[s] for s in SEEDS]
        res["controls"].update({k: val for k, val in results[SEEDS[0]]["controls"].items() if k not in res["controls"]})
        stage, flags = P.ladder_stage(res, L)
        v_topk = P.Variant(**{**v.__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
        topk_net = P.med([r[f"net@{L.main:g}"] for r in P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))["per_face"]["test"]])
        pseudo = P.eval_pseudo(L, v, sv, sp, vd, G, seed=SEEDS[0]) if sv is not None else None
        T = res["per_face"]["test"]
        main = f"net@{L.main:g}"
        test_med = P.med([r[main] for r in T])
        pseudo_sign = "-" if pseudo is None else (("same" if np.sign(pseudo[main]) == np.sign(test_med) else "flip") + f"({pseudo[main]:+.1f})")
        row = P.tsv_row(res, L, decision="TBD", report_link=f"reports/hd_{trial[2:]}.md", ladder_stage=stage, pseudo_sign=pseudo_sign)
        P.append_tsv(row, TSV)
        extra = [f"- **vs {A_REF} (f 10)**: net@38 {test_med:+.1f} vs {float(ref.net_main_med):+.1f} | slip {P.med([r['net_slip'] for r in T]):+.1f} vs {float(ref.net_slip_med):+.1f} | "
                 f"cn Sharpe {P.med([r['cn_sharpe'] for r in T]):+.2f} vs {float(ref.cn_sharpe):+.2f} | maxDD {P.med([r['cn_maxdd'] for r in T]):+.2f} vs {float(ref.cn_maxdd):+.2f} | "
                 f"f {P.med([r['f_daily'] for r in T]):.2f} vs {float(ref.f_daily):.2f} | vol20 rank {P.med([r['vol20_rank'] for r in T]):.3f} vs {float(ref.vol20_rank):.3f}"]
        lines += _stats_lines(name, res, L, G, nets, SEEDS, s_med, topk_net, pseudo, pseudo_sign, stage, flags, extra, len(names), f"(theta target {f_t}/day)")
        print("\n".join(lines[-40:-30]), flush=True)
        pickle.dump({"thetas": res["thetas"], "seed_nets": nets, "reported_seed": s_med, "k_target": f_t,
                     "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                    open(scores_path(name), "wb"))
    lines.append(f"({time.time()-t0:.0f}s)")
    _write_tables(trial, lines)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV rows appended (decision TBD)", flush=True)


# ── HD010 / HD011: retrain A x cls38 with one change ───────────────────────
def run_train(trial: str, spec: dict, n_junk: int, seeds, skip_pseudo: bool) -> None:
    t0 = time.time()
    idx, cols, cp, pools, G, L, A = _load(spec["leg"])
    names = list(A)
    F = dict(A)
    R_label = (L.R - L.slip) if spec["label_slip"] else L.R          # label-only change for HD011; evaluation stays on L.R
    ytail = tail_label(L.R, L.ok)
    label_note = "(label net = R − slip − c)" if spec["label_slip"] else "(exit c02)"
    print(f"[{trial}] leg {L.name} tau {TAU} repr {REPR} label {LABEL} {label_note} | features {len(names)} | "
          f"pool cells DEV {int(L.ok.loc[G.dev].sum().sum()):,} | pool mean R {float(L.R[L.ok].stack().mean())*1e4:+.1f} bps slip {float(L.slip[L.ok].stack().mean())*1e4:.1f}", flush=True)
    anchor = pickle.load(open(ANCHOR_PKL, "rb"))["over"]["main"]
    a_src = pickle.load(open(scores_path(A_REF), "rb"))
    a_layer = a_src["main_by_seed"][a_src["reported_seed"]]
    ref = _tsv_ref(A_REF)
    results, outs = {}, {}
    for s in seeds:
        light = s != seeds[0]
        out = run_variant(KIND, F, names, R_label, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
        outs[s] = out
        controls = {"fixed_epoch": out["fixed_epoch"], "w4_anchor": anchor, "a_layer": a_layer}
        if not light:
            controls["junk"] = out["junk"]
            controls["scalars"] = out["scalars"]
        v = P.Variant(trial=trial, leg=L.name, tau=TAU, repr=REPR, model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                      selection="theta", k_target=L.k_max, prereg="Y", scores=out["main"], controls=controls)
        results[s] = P.evaluate(L, v, G, seed=s)
        m = P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]])
        print(f"[{trial}] seed {s}: TEST net@{L.main:g} med {m:+.1f} | slip {P.med([r['net_slip'] for r in results[s]['per_face']['test']]):+.1f} | "
              f"rank-IC {P.med([r['rank_ic'] for r in results[s]['per_face']['test']]):+.4f} | f {P.med([r['f_daily'] for r in results[s]['per_face']['test']]):.2f} ({time.time()-t0:.0f}s)", flush=True)
    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    res = results[s_med]
    v = res["variant"]
    v.seed_nets = [nets[s] for s in seeds]
    res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
    stage, flags = P.ladder_stage(res, L)
    v_topk = P.Variant(**{**v.__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
    topk_net = P.med([r[f"net@{L.main:g}"] for r in P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))["per_face"]["test"]])
    pseudo = None
    if not skip_pseudo:
        sv, sp, vd = run_pseudo(KIND, F, names, R_label, L.ok, L.main, G, seed=seeds[0])
        pseudo = P.eval_pseudo(L, v, sv, sp, vd, G, seed=seeds[0])
    T = res["per_face"]["test"]
    main = f"net@{L.main:g}"
    test_med = P.med([r[main] for r in T])
    pseudo_sign = "-" if pseudo is None else (("same" if np.sign(pseudo[main]) == np.sign(test_med) else "flip") + f"({pseudo[main]:+.1f})")
    row = P.tsv_row(res, L, decision="TBD", report_link=f"reports/hd_{trial[2:]}.md", ladder_stage=stage, pseudo_sign=pseudo_sign)
    P.append_tsv(row, TSV)
    pickle.dump({"main_by_seed": {s: outs[s]["main"] for s in seeds}, "fixed_epoch": outs[seeds[0]]["fixed_epoch"],
                 "gain": outs[seeds[0]]["gain"], "scalars": outs[seeds[0]].get("scalars", {}), "thetas": res["thetas"],
                 "seed_nets": nets, "reported_seed": s_med, "label": LABEL, "kind": KIND, "repr": REPR, "leg": L.name,
                 "label_slip": spec["label_slip"], "names": names,
                 "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                open(scores_path(trial), "wb"))
    ctl = res["controls"]
    extra = [f"- **vs {A_REF}** (TEST medians): net@38 {test_med:+.1f} vs {float(ref.net_main_med):+.1f} | gross {P.med([r['gross'] for r in T]):+.1f} vs {float(ref.net_main_med) + 38.0:+.1f} | "
             f"**slip {P.med([r['net_slip'] for r in T]):+.1f} vs {float(ref.net_slip_med):+.1f}** | minfee {P.med([r['net_minfee'] for r in T]):+.1f} vs {float(ref.net_minfee_med):+.1f} | "
             f"rank-IC {P.med([r['rank_ic'] for r in T]):+.4f} vs {float(ref.rank_ic_med):+.4f} | cn Sharpe {P.med([r['cn_sharpe'] for r in T]):+.2f} vs {float(ref.cn_sharpe):+.2f} | "
             f"f {P.med([r['f_daily'] for r in T]):.2f} vs {float(ref.f_daily):.2f} | vol20 rank {P.med([r['vol20_rank'] for r in T]):.3f} vs {float(ref.vol20_rank):.3f}",
             f"- {A_REF} model scored on this leg (a_layer arm, top-10): net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f} | best_iter {outs[seeds[0]]['best_iter']}",
             f"- feature gain top-15: " + ", ".join(f"{k} {v_:.1%}" for k, v_ in outs[seeds[0]]["gain"].head(15).items())]
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", ""]
    lines += _stats_lines(trial, res, L, G, nets, seeds, s_med, topk_net, pseudo, pseudo_sign, stage, flags, extra, len(names), label_note)
    lines.append(f"({time.time()-t0:.0f}s)")
    _write_tables(trial, lines)
    print("\n".join(lines[2:16]), flush=True)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV row appended (decision TBD)", flush=True)


# ── audits on the HD002 action subset ──────────────────────────────────────
def run_audit() -> None:
    t0 = time.time()
    idx, cols, cp, pools, G, L, A = _load("overnight")
    src = pickle.load(open(scores_path(A_REF), "rb"))
    s = src["reported_seed"]
    v = P.Variant(trial=A_REF, leg=L.name, tau=TAU, repr=REPR, model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                  selection="theta", k_target=L.k_max, scores=src["main_by_seed"][s], controls={})
    res = P.evaluate(L, v, G, seed=s, faces=("test",))
    T = res["per_face"]["test"]
    # (1) min-fee line vs lot size: per-side fee = max(notional x 14.25 bps x discount, 20 TWD), notional = px x 1000 x lots
    disc = P.discount_for_tier(L.tax, L.main)
    rows = []
    for lots in LOTS:
        notional = L.entry_px * P.LOT_SHARES * lots
        fee_side = np.maximum(P.FEE_BPS_FULL * disc / 1e4 * notional, P.MIN_FEE_TWD) / notional
        cost = L.tax / 1e4 + 2.0 * fee_side
        nets_f, floor_share = [], []
        for r in T:
            M = r["M"]
            days = M.index
            nets_f.append(P.per_trade_net((L.R - cost).loc[days], M)[0])
            fs = (fee_side.loc[days] > P.FEE_BPS_FULL * disc / 1e4 * 1.001).where(M)      # float32 notional: relative test
            floor_share.append(float(fs.sum().sum() / max(M.sum().sum(), 1)))
        rows.append({"lots": lots, "notional_med_TWD": int(np.nanmedian((L.entry_px * P.LOT_SHARES * lots).where(pd.concat([r["M"] for r in T])).stack())),
                     "net_minfee_med": round(P.med(nets_f), 1), "net_minfee_folds": np.round(nets_f, 1).tolist(),
                     "share_actions_at_floor": round(P.med(floor_share), 3)})
    minfee_tab = pd.DataFrame(rows)
    # (2) buyability: entry VWAP distance to limit-up on the action subset
    prev = prev_close_panel(idx, cols)
    lu = pd.DataFrame(limit_up(prev.to_numpy()), index=idx, columns=cols)
    tick = pd.DataFrame(tick_size(lu.to_numpy()), index=idx, columns=cols)
    dist_ticks = (lu - cp["vwap_c10"]) / tick
    dist_pct = (lu / cp["vwap_c10"] - 1.0) * 1e4
    p13_pct = (lu / cp["p1300"] - 1.0) * 1e4
    brow = []
    for r in T:
        M = r["M"]
        d = dist_ticks.loc[M.index].where(M).stack()
        dp = dist_pct.loc[M.index].where(M).stack()
        d13 = p13_pct.loc[M.index].where(M).stack()
        net = (L.R - L.main / 1e4).loc[M.index].where(M).stack() * 1e4
        near = dp <= 100.0
        brow.append({"fold": r["fold"], "actions": int(M.sum().sum()), "dist_ticks_p10": round(float(d.quantile(0.1)), 1), "dist_ticks_med": round(float(d.median()), 1),
                     "share_within_1tick": round(float((d <= 1.0).mean()), 4), "share_within_1pct": round(float(near.mean()), 3),
                     "share_p1300_within_1pct": round(float((d13 <= 100.0).mean()), 3),
                     "net_near_LU(<=1%)": round(float(net[near].mean()), 1) if near.any() else np.nan, "net_far": round(float(net[~near].mean()), 1)})
    buy_tab = pd.DataFrame(brow)
    pool_all = build_leg("overnight", idx, cols, cp, pools, w4_pool=True).ok
    lines = [f"# P3 audits on the {A_REF} action subset (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"> TEST face, reported seed {s}, theta abstention (K_max {L.k_max}); {sum(int(r['M'].sum().sum()) for r in T)} actions over 4 folds.", "",
             "## 1. Min-fee line vs lot size (design §2.3: per-side fee = max(notional × 0.1425 % × discount, 20 TWD); 38.0 tier ⇒ discount "
             f"{disc:.2f} ⇒ floor binds below notional {P.MIN_FEE_TWD / (P.FEE_BPS_FULL * disc / 1e4):,.0f} TWD)", "", md(minfee_tab), "",
             f"- reference: net@38 (no floor) med {P.med([r['net@38'] for r in T]):+.1f}; 1-lot min-fee line in the TSV = {P.med([r['net_minfee'] for r in T]):+.1f}", "",
             "## 2. Buyability (entry VWAP vs limit-up; pool already excludes entry VWAP ≥ LU − 0.5 tick)", "",
             f"- pool cells removed by the buyability filter: {int(pool_all.sum().sum() - L.ok.sum().sum()):,} of {int(pool_all.sum().sum()):,} ({1 - L.ok.sum().sum() / pool_all.sum().sum():.2%})", "",
             md(buy_tab), "",
             f"- LU-entry share on the action subset: {P.med([r['lu_entry_pct'] for r in T]):.4f} (should be 0)", "", f"({time.time()-t0:.0f}s)"]
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "hd_p3_audit_tables.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", choices=list(TRIALS))
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--skip-pseudo", action="store_true")
    a = ap.parse_args()
    if a.audit:
        run_audit()
        return
    if not a.trial:
        ap.error("--trial or --audit required")
    spec = TRIALS[a.trial]
    if spec["mode"] == "reeval":
        run_hd009(a.trial, spec, a.skip_pseudo)
    else:
        run_train(a.trial, spec, a.junk, tuple(int(s) for s in a.seeds.split(",")), a.skip_pseudo)


if __name__ == "__main__":
    main()
