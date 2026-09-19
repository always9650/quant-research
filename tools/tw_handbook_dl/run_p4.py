"""P4 driver -- intraday leg (tau 09:30 / 10:00) with the P1-P3 best pipeline (design.md §7 P4; frozen §3-§6).

Pipeline = the HD002 recipe on the intraday legs: A layer (66 / 68 cols at tau) x 3-class {net > +43.5, |net| <= 43.5,
net < -43.5} (class weight = inverse prior) x LightGBM (3 seeds; seed 0 carries fixed_epoch / shuffle / positive control /
junk 20) x isotonic + theta inverted on inner-val (K_max 5) x `panel.evaluate` (every §2.3 column), pseudo-test once.

    HD012  tau 09:30, leg intraday_0930 (buy vwap_c03 -> sell vwap_c10), A 66 cols x cls43.5    -- vs the W4 anchor HD000-intra
                                                                                                    (feature set + label are the change)
    HD013  tau 10:00, leg intraday_1000 (buy vwap_c04 -> sell vwap_c10), A 68 cols x cls43.5    -- vs HD012: tau only
                                                                                                    (anchor: `anchor_w4 --anchor --legs intra1000`)
    HD014  tau 09:30, A+B: Transformer encoder on the 6-bin path (09:00, 09:30] ⊕ A -> MLP -> cls43.5  -- vs HD012: B layer only
    HD015  tau 10:00, A+B: same encoder on the 12-bin path (09:00, 10:00]                             -- vs HD013: B layer only
    HD016 / HD017  monetisation round -- design §7 only says "變現一輪": the concrete cell is fixed with the user after the
                   HD012 / HD013 gate and passed as `--spec` (mode train + label_slip, mode train on an *_c09 leg, or mode
                   reeval with theta targets); non-preregistered unless the spec says otherwise.

Encoder for HD014 / HD015 = Transformer (P2 arithmetic best: HD007 was the only B variant to pass all four stage-2 criteria;
its junk arm was the most informative; at T = 6 / 12 bins its cost is a fraction of the 48-bin run).
The B-layer sequences come from the 13:00 cache truncated to the bins known at tau (`train_seq.Rows(cache_tau="13:00")`).

Gate (design §6 stage 1 + the P4 instruction): if HD012 and HD013 both have rank-IC <= 0 or <= their junk p95
(the W4 -0.15 reversal reproduced), `--gate` exits 1 and the chain stops before HD014 (STOP and ask the user).

    # smoke (timing only, writes nothing): 1 seed, junk 0, no pseudo, all 4 folds
    uv run --no-sync python -m tools.tw_handbook_dl.run_p4 --trial HD012 --smoke
    nohup uv run --no-sync python -m tools.tw_handbook_dl.run_p4 --trial HD012 > logs/hd_012.log 2>&1 &
    uv run --no-sync python -m tools.tw_handbook_dl.run_p4 --audit --leg intraday_0930      # HD012 report §4 audits
    uv run --no-sync python -m tools.tw_handbook_dl.run_p4 --gate                            # exit 0 = run HD014/015
    uv run --no-sync python -m tools.tw_handbook_dl.run_p4 --trial HD016 --spec '{"mode":"train","leg":"intraday_0930","label_slip":true,"prereg":"N"}'
"""
from __future__ import annotations

import argparse
import json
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
from tools.tw_handbook_dl.legs import LEG_WINDOWS, build_leg, load_base  # noqa: E402
from tools.tw_handbook_dl.run_p1 import ANCHOR_PKL, REPORTS, SEEDS, TSV, scores_path  # noqa: E402
from tools.tw_handbook_dl.train_gbdt import run_pseudo, run_variant, tail_label  # noqa: E402

LABEL, KIND = "cls43.5", "cls"
ENC = "transformer"
CACHE_TAU = "13:00"                                   # the only sequence cache; truncated to TAU_BINS[tau] by Rows
TAU_OF_LEG = {"intraday_0930": "09:30", "intraday_1000": "10:00", "intraday_0930_c09": "09:30", "intraday_1000_c09": "10:00"}
ANCHOR_KEY = {"intraday_0930": "intra", "intraday_1000": "intra1000", "intraday_0930_c09": "intra", "intraday_1000_c09": "intra1000"}
A_REF_OF_TAU = {"09:30": "HD012", "10:00": "HD013"}   # stage-2 A-layer reference per tau (the P4 A-layer trials)
TRIALS = {
    "HD012": dict(mode="train", leg="intraday_0930", label_slip=False, prereg="Y"),
    "HD013": dict(mode="train", leg="intraday_1000", label_slip=False, prereg="Y"),
    "HD014": dict(mode="seq", leg="intraday_0930", model=ENC, prereg="Y"),
    "HD015": dict(mode="seq", leg="intraday_1000", model=ENC, prereg="Y"),
    "HD016": None,                                    # fixed with the user after the gate (--spec)
    "HD017": None,
}
LOTS = (1, 3, 10)


# ── shared ─────────────────────────────────────────────────────────────────
def _load(leg_name: str):
    idx, cols, cp, pools, _ = load_base()
    G = Grading(idx)
    L = build_leg(leg_name, idx, cols, cp, pools)
    feats = pd.read_pickle(out_path(TAU_OF_LEG[leg_name]))
    A = {k: v.astype(float) for k, v in feats["A"].items()}
    return idx, cols, cp, pools, G, L, A


def _anchor(leg_name: str):
    key = ANCHOR_KEY[leg_name]
    store = pickle.load(open(ANCHOR_PKL, "rb"))
    if key not in store:
        raise SystemExit(f"W4 anchor '{key}' missing in {ANCHOR_PKL}: run  anchor_w4 --anchor --legs {key} --out reports/hd_000_anchor_{key}_tables.md  first")
    return store[key]["main"]


def _tsv_ref(trial: str) -> pd.Series | None:
    t = pd.read_csv(TSV, sep="\t", dtype=str)
    t = t[t.trial == trial]
    return None if t.empty else t.iloc[-1]


def _a_ref(leg_name: str, trial: str):
    """The A-layer reference scores for this tau (HD012 / HD013), or None when the trial is the reference itself."""
    ref = A_REF_OF_TAU[TAU_OF_LEG[leg_name]]
    if ref == trial or not os.path.exists(scores_path(ref)):
        return ref, None
    src = pickle.load(open(scores_path(ref), "rb"))
    return ref, src["main_by_seed"][src["reported_seed"]]


def _stats_lines(trial: str, res: dict, L: P.Leg, tau: str, nets: dict, seeds, s_med, topk_net: float, pseudo, pseudo_sign: str,
                 stage: str, flags: dict, extra: list[str], names_n: int, label_note: str, a_ref: str) -> list[str]:
    T = res["per_face"]["test"]
    v = res["variant"]
    main = f"net@{L.main:g}"
    g = lambda k_: [r[k_] for r in T]  # noqa: E731
    ctl = res["controls"]
    test_med = P.med(g(main))
    other = [c for c in L.ladder if c != L.main]
    rel = pd.concat([r["reliability"].assign(fold=r["fold"]) for r in T if len(r["reliability"])])
    rel_tab = rel.groupby("bin").apply(lambda d: pd.Series({"n": int(d.n.sum()), "p_hat": float(np.average(d.p_hat, weights=d.n)),
                                                             "realised": float(np.average(d.realised, weights=d.n))})).reset_index()
    lines = [f"## {v.trial} — {L.name} τ={tau} repr={v.repr} model={v.model} label={v.label} k_target={v.k_target} {label_note} ({names_n} features; reported seed {s_med}; seeds net@{L.main:g} {[round(nets[s], 1) for s in seeds]})", "",
             f"- TEST face net@{L.main:g} folds {np.round(g(main), 1).tolist()} med **{test_med:+.1f}** Q1 {P.q1(g(main)):+.1f} | gross {P.med(g('gross')):+.1f} | "
             + " | ".join(f"@{c:g} {P.med(g(f'net@{c:g}')):+.1f}" for c in other)
             + f" | **slip {P.med(g('net_slip')):+.1f}** | minfee {P.med(g('net_minfee')):+.1f} | top-{L.k_max} (no abstention) {topk_net:+.1f}",
             f"- rank-IC med {P.med(g('rank_ic')):+.4f} Q1 {P.q1(g('rank_ic')):+.4f} (IR {P.med(g('ir')):+.3f}) | MI lb {P.med(g('mi_lb')):.4f} vs null95 {P.med([r['mi_null95'] - r['mi_null_mean'] for r in T]):.4f} | prec@10 {P.med(g('prec10')):.3f} | AUC {P.med(g('auc')):.3f} | ECE {P.med(g('ece')):.3f}",
             f"- abstention: θ {np.round(res['thetas'], 3).tolist()} | f {P.med(g('f_daily')):.2f}/day (folds {np.round(g('f_daily'), 2).tolist()}) | actions {sum(g('n_actions'))} | win {P.med(g('win_rate')):.3f}",
             f"- capital-neutral (K_max {L.k_max}): ann {P.med(g('cn_ann')):+.2f}% Sharpe {P.med(g('cn_sharpe')):+.2f} maxDD {P.med(g('cn_maxdd')):+.2f}% | %days>0 {P.med(g('pct_days_pos')):.2f} | years {'/'.join(r['years_sign'] for r in T)}",
             f"- nulls: random-k p50 {P.med(g('randk_p50')):+.1f} p95 {P.med(g('randk_p95')):+.1f} | same-f abstain p95 {P.med(g('randabst_p95')):+.1f} (Sharpe p95 {P.med(g('randabst_sharpe_p95')):+.2f}) | roll p95 {P.med(g('roll_p95')):+.1f} | 0050 24h {P.med(g('etf0050_24h')):+.1f}",
             f"- controls: junk p95 IC {ctl.get('junk_p95_ic', np.nan):+.4f} net {ctl.get('junk_p95_net', np.nan):+.1f} | shuffle IC {ctl.get('shuffle_ic', np.nan):+.4f} | poscontrol IC {ctl.get('poscontrol_ic', np.nan):+.3f} | fixed-epoch net {ctl.get('fixed_epoch_net', np.nan):+.1f} | "
             f"A-layer ({a_ref}) net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f} | **W4 anchor net {ctl.get('w4_anchor_net', np.nan):+.1f} (IC {ctl.get('w4_anchor_ic', np.nan):+.4f})**",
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


def _report(trial: str, res: dict, L: P.Leg, outs: dict, seeds, results: dict, G: Grading, pseudo, t0: float,
            label_note: str, names_n: int, a_ref: str, extra_head: list[str], write: bool) -> None:
    v = res["variant"]
    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    stage, flags = P.ladder_stage(res, L)
    v_topk = P.Variant(**{**v.__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
    topk_net = P.med([r[f"net@{L.main:g}"] for r in P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))["per_face"]["test"]])
    T = res["per_face"]["test"]
    main = f"net@{L.main:g}"
    test_med = P.med([r[main] for r in T])
    pseudo_sign = "-" if pseudo is None else (("same" if np.sign(pseudo[main]) == np.sign(test_med) else "flip") + f"({pseudo[main]:+.1f})")
    tau = TAU_OF_LEG[L.name]
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", ""]
    lines += _stats_lines(trial, res, L, tau, nets, seeds, s_med, topk_net, pseudo, pseudo_sign, stage, flags, extra_head, names_n, label_note, a_ref)
    lines.append(f"({time.time()-t0:.0f}s)")
    print("\n".join(lines[2:16]), flush=True)
    if not write:
        print(f"[{trial}] smoke: nothing written ({time.time()-t0:.0f}s)", flush=True)
        return
    row = P.tsv_row(res, L, decision="TBD", report_link=f"reports/hd_{trial[2:]}.md", ladder_stage=stage, pseudo_sign=pseudo_sign)
    P.append_tsv(row, TSV)
    _write_tables(trial, lines)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV row appended (decision TBD)", flush=True)


# ── mode train: A x cls43.5 LightGBM (HD012 / HD013 / slip-in-label / exit-window variants) ───────────
def run_train(trial: str, spec: dict, n_junk: int, seeds, skip_pseudo: bool, smoke: bool) -> None:
    t0 = time.time()
    leg_name = spec["leg"]
    idx, cols, cp, pools, G, L, A = _load(leg_name)
    tau = TAU_OF_LEG[leg_name]
    names = list(A)
    F = dict(A)
    label_slip = bool(spec.get("label_slip", False))
    R_label = (L.R - L.slip) if label_slip else L.R          # label-only change (HD011 pattern); evaluation stays on L.R
    ytail = tail_label(L.R, L.ok)
    w = LEG_WINDOWS[leg_name]
    label_note = "(label net = R − slip − c)" if label_slip else f"(buy vwap_{w['entry']} → sell vwap_{w['exit']})"
    if smoke:
        seeds, n_junk, skip_pseudo = (seeds[0],), 0, True
    print(f"[{trial}] leg {L.name} tau {tau} repr A label {LABEL} {label_note} | features {len(names)} | seeds {seeds} junk {n_junk} pseudo {not skip_pseudo} | "
          f"pool cells DEV {int(L.ok.loc[G.dev].sum().sum()):,} | pool mean R {float(L.R[L.ok].stack().mean())*1e4:+.1f} bps slip {float(L.slip[L.ok].stack().mean())*1e4:.1f}", flush=True)
    anchor = _anchor(leg_name)
    a_ref, a_layer = _a_ref(leg_name, trial)
    results, outs = {}, {}
    for s in seeds:
        light = s != seeds[0]
        out = run_variant(KIND, F, names, R_label, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
        outs[s] = out
        controls = {"fixed_epoch": out["fixed_epoch"], "w4_anchor": anchor}
        if a_layer is not None:
            controls["a_layer"] = a_layer
        if not light:
            controls["junk"] = out["junk"]
            controls["scalars"] = out["scalars"]
        v = P.Variant(trial=trial, leg=L.name, tau=tau, repr="A", model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                      selection="theta", k_target=L.k_max, prereg=spec.get("prereg", "Y"), scores=out["main"], controls=controls)
        results[s] = P.evaluate(L, v, G, seed=s)
        Ts = results[s]["per_face"]["test"]
        print(f"[{trial}] seed {s}: TEST net@{L.main:g} med {P.med([r[f'net@{L.main:g}'] for r in Ts]):+.1f} | slip {P.med([r['net_slip'] for r in Ts]):+.1f} | "
              f"rank-IC {P.med([r['rank_ic'] for r in Ts]):+.4f} | f {P.med([r['f_daily'] for r in Ts]):.2f} | best_iter {out['best_iter']} ({time.time()-t0:.0f}s)", flush=True)
    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    res = results[s_med]
    res["variant"].seed_nets = [nets[s] for s in seeds]
    res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
    pseudo = None
    if not skip_pseudo:
        sv, sp, vd = run_pseudo(KIND, F, names, R_label, L.ok, L.main, G, seed=seeds[0])
        pseudo = P.eval_pseudo(L, res["variant"], sv, sp, vd, G, seed=seeds[0])
    if not smoke:
        pickle.dump({"main_by_seed": {s: outs[s]["main"] for s in seeds}, "fixed_epoch": outs[seeds[0]]["fixed_epoch"],
                     "gain": outs[seeds[0]]["gain"], "scalars": outs[seeds[0]].get("scalars", {}), "thetas": res["thetas"],
                     "seed_nets": nets, "reported_seed": s_med, "label": LABEL, "kind": KIND, "repr": "A", "leg": L.name, "tau": tau,
                     "label_slip": label_slip, "names": names, "best_iter": {s: outs[s]["best_iter"] for s in seeds},
                     "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                    open(scores_path(trial), "wb"))
    T = res["per_face"]["test"]
    ctl = res["controls"]
    extra = [f"- **vs W4 anchor ({ANCHOR_KEY[leg_name]}, top-{L.k_max} tail q=2%)**: net@{L.main:g} {P.med([r[f'net@{L.main:g}'] for r in T]):+.1f} vs {ctl.get('w4_anchor_net', np.nan):+.1f} | "
             f"rank-IC {P.med([r['rank_ic'] for r in T]):+.4f} vs {ctl.get('w4_anchor_ic', np.nan):+.4f} | slip {P.med([r['net_slip'] for r in T]):+.1f}",
             f"- best_iter {outs[seeds[0]]['best_iter']} | feature gain top-15: " + ", ".join(f"{k} {v_:.1%}" for k, v_ in outs[seeds[0]]["gain"].head(15).items())]
    ref = _tsv_ref(a_ref) if a_ref != trial else None
    if ref is not None:
        extra.insert(1, f"- **vs {a_ref}** (TEST medians): net@{L.main:g} {P.med([r[f'net@{L.main:g}'] for r in T]):+.1f} vs {float(ref.net_main_med):+.1f} | "
                        f"slip {P.med([r['net_slip'] for r in T]):+.1f} vs {float(ref.net_slip_med):+.1f} | rank-IC {P.med([r['rank_ic'] for r in T]):+.4f} vs {float(ref.rank_ic_med):+.4f} | "
                        f"cn Sharpe {P.med([r['cn_sharpe'] for r in T]):+.2f} vs {float(ref.cn_sharpe):+.2f} | f {P.med([r['f_daily'] for r in T]):.2f} vs {float(ref.f_daily):.2f} | "
                        f"vol20 rank {P.med([r['vol20_rank'] for r in T]):.3f} vs {float(ref.vol20_rank):.3f} | {a_ref} model scored on this leg (a_layer, top-{L.k_max}): net {ctl.get('a_layer_net', np.nan):+.1f} IC {ctl.get('a_layer_ic', np.nan):+.4f}")
    _report(trial, res, L, outs, seeds, results, G, pseudo, t0, label_note, len(names), a_ref, extra, write=not smoke)
    if smoke:
        # seed 0 full = main(2 fits) + fixed(2) + shuffle(1 ES) + poscontrol(1) + junk 20 (ES) ≈ 26 fits vs 4 in the smoke;
        # seeds 1-2 = 4 fits each; pseudo ≈ 2 fits x 1.4 (DEV-sized)
        el = time.time() - t0
        print(f"[{trial}] estimate: smoke {el/60:.1f} min (4 fits x 4 folds + eval) -> full ≈ {el * (26 + 8 + 3) / 4 / 60:.0f} min "
              f"(seed 0 with junk 20 ≈ {el * 26 / 4 / 60:.0f} min, seeds 1-2 ≈ {el * 8 / 4 / 60:.0f} min, pseudo ≈ {el * 3 / 4 / 60:.0f} min)", flush=True)


# ── mode seq: A+B (encoder on the truncated path) x cls43.5 (HD014 / HD015) ─────────────────────────
def run_seq(trial: str, spec: dict, n_junk: int, seeds, skip_pseudo: bool, smoke: bool) -> None:
    from tools.tw_handbook_dl.train_seq import Rows, run_pseudo_seq, run_variant_seq
    t0 = time.time()
    leg_name, model = spec["leg"], spec.get("model", ENC)
    repr_ = spec.get("repr", "A+B")
    if model == "mlp" and n_junk:
        n_junk = 0
    idx, cols, cp, pools, G, L, A = _load(leg_name)
    tau = TAU_OF_LEG[leg_name]
    names = list(A)
    ytail = tail_label(L.R, L.ok)
    D = Rows(tau, A, names, L.R, L.ok, L.main, G, cache_tau=CACHE_TAU)
    print(f"[{trial}] leg {L.name} tau {tau} repr {repr_} model {model} label {LABEL} | A features {len(names)} | seq {tuple(D.X.shape[1:])} "
          f"(cache {CACHE_TAU} truncated) | pool cells DEV {int(L.ok.loc[G.dev].sum().sum()):,}", flush=True)
    if smoke:                 # timing only: 1 fold, 1 seed, 2 epochs, 1 junk draw (run_p2 convention)
        ts = time.time()
        out = run_variant_seq(model, D, L.R, L.ok, L.main, G, seed=seeds[0], n_junk=1, light=False, tail_for_prec=ytail, max_epochs=2, folds=G.folds[:1])
        el = time.time() - ts
        v = P.Variant(trial=trial, leg=L.name, tau=tau, repr=repr_, model=model, label=LABEL, label_kind=KIND, c_bps=L.main,
                      selection="theta", k_target=L.k_max, scores=[out["main"][0]], controls={})
        r = P.evaluate(L, v, G, seed=0)["per_face"]["test"][0]
        print(f"[{trial}] smoke fold 1 (2 epochs): TEST net@{L.main:g} {r[f'net@{L.main:g}']:+.1f} rank-IC {r['rank_ic']:+.4f} f {r['f_daily']:.2f} | "
              f"contrib {out['contrib'].round(4).to_dict('records')[0]} | {el:.0f}s", flush=True)
        per_epoch = el / 38.0
        full_seed0 = per_epoch * (30 + 30 * 1.4 + 10 + 10 * 1.4 + 30 + 10 + 20 * 30) * 4
        light = per_epoch * (30 + 30 * 1.4 + 10 + 10 * 1.4) * 4
        pseudo = per_epoch * (30 + 30 * 1.6)
        print(f"[{trial}] estimate (upper bound, every ES run at 30 epochs): per-epoch {per_epoch:.1f}s | seed 0 {full_seed0/60:.0f} min "
              f"| seeds 1-2 {2*light/60:.0f} min | pseudo {pseudo/60:.0f} min | total ~{(full_seed0+2*light+pseudo)/60:.0f} min", flush=True)
        return
    anchor = _anchor(leg_name)
    a_ref, a_layer = _a_ref(leg_name, trial)
    if a_layer is None:
        raise SystemExit(f"[{trial}] stage-2 A-layer reference {a_ref} scores missing: run it first")
    results, outs = {}, {}
    for s in seeds:
        light = s != seeds[0]
        out = run_variant_seq(model, D, L.R, L.ok, L.main, G, seed=s, n_junk=0 if light else n_junk, light=light, tail_for_prec=ytail)
        outs[s] = out
        controls = {"fixed_epoch": out["fixed_epoch"], "w4_anchor": anchor, "a_layer": a_layer}
        if not light:
            controls["junk"] = out["junk"]
            controls["scalars"] = out["scalars"]
        v = P.Variant(trial=trial, leg=L.name, tau=tau, repr=repr_, model=model, label=LABEL, label_kind=KIND, c_bps=L.main,
                      selection="theta", k_target=L.k_max, prereg=spec.get("prereg", "Y"), scores=out["main"], controls=controls)
        results[s] = P.evaluate(L, v, G, seed=s)
        Ts = results[s]["per_face"]["test"]
        print(f"[{trial}] seed {s}: TEST net@{L.main:g} med {P.med([r[f'net@{L.main:g}'] for r in Ts]):+.1f} | rank-IC {P.med([r['rank_ic'] for r in Ts]):+.4f} "
              f"| f {P.med([r['f_daily'] for r in Ts]):.2f} | best_epoch {out['best_iter']} ({time.time()-t0:.0f}s)", flush=True)
    nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
    s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
    res = results[s_med]
    res["variant"].seed_nets = [nets[s] for s in seeds]
    res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
    pseudo = None
    if not skip_pseudo:
        sv, sp, vd = run_pseudo_seq(model, D, L.R, L.ok, L.main, G, seed=seeds[0])
        pseudo = P.eval_pseudo(L, res["variant"], sv, sp, vd, G, seed=seeds[0])
    pickle.dump({"main_by_seed": {s: outs[s]["main"] for s in seeds}, "fixed_epoch": outs[seeds[0]]["fixed_epoch"],
                 "gain": outs[seeds[0]]["gain"], "contrib": {s: outs[s]["contrib"] for s in seeds},
                 "curves": {s: outs[s]["curves"] for s in seeds}, "best_iter": {s: outs[s]["best_iter"] for s in seeds},
                 "scalars": outs[seeds[0]].get("scalars", {}), "thetas": res["thetas"], "timing": {s: outs[s]["timing"] for s in seeds},
                 "seed_nets": nets, "reported_seed": s_med, "label": LABEL, "kind": KIND, "repr": repr_, "model": model, "leg": L.name,
                 "tau": tau, "names": names,
                 "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                open(scores_path(trial), "wb"))
    T = res["per_face"]["test"]
    main = f"net@{L.main:g}"
    ref = _tsv_ref(a_ref)
    g = lambda k_: [r[k_] for r in T]  # noqa: E731
    v_topk = P.Variant(**{**res["variant"].__dict__, "selection": "topk", "controls": {}, "seed_nets": []})
    topk_net = P.med([r[main] for r in P.evaluate(L, v_topk, G, seed=s_med, faces=("test",))["per_face"]["test"]])
    cmp = {"rank_ic": (P.med(g("rank_ic")), float(ref.rank_ic_med)), "ir": (P.med(g("ir")), float(ref.ir_med)),
           "net_med": (P.med(g(main)), float(ref.net_main_med)), "net_q1": (P.q1(g(main)), float(ref.net_main_q1)),
           "cn_sharpe": (P.med(g("cn_sharpe")), float(ref.cn_sharpe)), f"top{L.k_max}_net": (topk_net, np.nan),
           "vol20_rank": (P.med(g("vol20_rank")), float(ref.vol20_rank))}
    s2 = all(cmp[k][0] > cmp[k][1] for k in ("rank_ic", "ir", "net_med")) and cmp["net_q1"][0] >= cmp["net_q1"][1]
    contrib = outs[seeds[0]]["contrib"]
    extra = [f"- **stage 2 vs {a_ref}** (TEST medians; B wins iff rank-IC, IR, net@{L.main:g} all higher and Q1 not lower): "
             + " | ".join(f"{k} {a:+.4f} vs {b:+.4f}" if k == "rank_ic" else f"{k} {a:+.2f} vs {b:+.2f}" for k, (a, b) in cmp.items())
             + f" → **{'B wins' if s2 else 'B does not win'}**",
             f"- contribution (inner-val rank-IC, seed 0, fold median; IC when zeroed): " + ", ".join(f"{k} {contrib[k].median():+.4f}" for k in contrib.columns),
             f"- best_epoch per seed {[outs[s]['best_iter'] for s in seeds]} | fold seconds (seed 0) {[round(outs[seeds[0]]['timing'][k]) for k in sorted(outs[seeds[0]]['timing'])]}",
             "", "### contribution block (inner-val rank-IC per fold, seed 0)", "", md(contrib.assign(fold=[1, 2, 3, 4][:len(contrib)]).round(4)), "",
             "### early-stopping curves (inner-val weighted CE per epoch, seed 0)", "",
             md(pd.DataFrame({f"fold {k+1}": pd.Series(c) for k, c in enumerate(outs[seeds[0]]["curves"])}).round(4).rename_axis("epoch-1").reset_index())]
    _report(trial, res, L, outs, seeds, results, G, pseudo, t0, f"(seq {tuple(D.X.shape[1:])} ⊕ A)", len(names), a_ref, extra, write=True)


# ── mode reeval: theta target f (HD009 pattern) on an existing model ─────────────────────────────────
def run_reeval(trial: str, spec: dict, skip_pseudo: bool) -> None:
    t0 = time.time()
    leg_name, src_trial = spec["leg"], spec["src"]
    idx, cols, cp, pools, G, L, A = _load(leg_name)
    tau = TAU_OF_LEG[leg_name]
    names = list(A)
    src = pickle.load(open(scores_path(src_trial), "rb"))
    ref = _tsv_ref(src_trial)
    anchor = _anchor(leg_name)
    inherited = {"junk_p95_ic": float(ref.junk_p95_ic), "junk_p95_net": float(ref.junk_p95_net), **src["scalars"]}
    print(f"[{trial}] re-evaluating {src_trial} scores (leg {L.name}, seeds {list(src['main_by_seed'])}) at k_target {spec['targets']}; "
          f"model-side arms inherited from {src_trial}: {inherited}", flush=True)
    sv = sp = vd = None
    if not skip_pseudo:
        R_label = (L.R - L.slip) if src.get("label_slip") else L.R
        sv, sp, vd = run_pseudo(KIND, dict(A), names, R_label, L.ok, L.main, G, seed=SEEDS[0])
    lines = [f"# {trial} tables (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"> {src_trial} scores re-evaluated with the theta target f ∈ {spec['targets']} (K_max {L.k_max} unchanged); model-side arms inherited from {src_trial}.", ""]
    seeds = tuple(src["main_by_seed"])
    for f_t in spec["targets"]:
        name = f"{trial}-f{f_t}"
        results = {}
        for s in seeds:
            controls = {"w4_anchor": anchor, "scalars": inherited}
            if s == seeds[0]:
                controls["fixed_epoch"] = src["fixed_epoch"]
            v = P.Variant(trial=name, leg=L.name, tau=tau, repr="A", model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                          selection="theta", k_target=f_t, prereg=spec.get("prereg", "N"), scores=src["main_by_seed"][s], controls=controls)
            results[s] = P.evaluate(L, v, G, seed=s)
        nets = {s: P.med([r[f"net@{L.main:g}"] for r in results[s]["per_face"]["test"]]) for s in seeds}
        s_med = sorted(seeds, key=lambda s: nets[s])[len(seeds) // 2]
        res = results[s_med]
        v = res["variant"]
        v.seed_nets = [nets[s] for s in seeds]
        res["controls"].update({k: val for k, val in results[seeds[0]]["controls"].items() if k not in res["controls"]})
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
        extra = [f"- **vs {src_trial} (f {L.k_max})**: net@{L.main:g} {test_med:+.1f} vs {float(ref.net_main_med):+.1f} | slip {P.med([r['net_slip'] for r in T]):+.1f} vs {float(ref.net_slip_med):+.1f} | "
                 f"cn Sharpe {P.med([r['cn_sharpe'] for r in T]):+.2f} vs {float(ref.cn_sharpe):+.2f} | maxDD {P.med([r['cn_maxdd'] for r in T]):+.2f} vs {float(ref.cn_maxdd):+.2f} | "
                 f"f {P.med([r['f_daily'] for r in T]):.2f} vs {float(ref.f_daily):.2f} | vol20 rank {P.med([r['vol20_rank'] for r in T]):.3f} vs {float(ref.vol20_rank):.3f}"]
        lines += _stats_lines(name, res, L, tau, nets, seeds, s_med, topk_net, pseudo, pseudo_sign, stage, flags, extra, len(names), f"(theta target {f_t}/day)", src_trial)
        print("\n".join(lines[-40:-30]), flush=True)
        pickle.dump({"thetas": res["thetas"], "seed_nets": nets, "reported_seed": s_med, "k_target": f_t, "src": src_trial, "leg": L.name,
                     "pseudo": {k: pseudo[k] for k in pseudo if k not in ("M", "cn_daily", "daily_main", "reliability")} if pseudo else None},
                    open(scores_path(name), "wb"))
    lines.append(f"({time.time()-t0:.0f}s)")
    _write_tables(trial, lines)
    print(f"[{trial}] done {time.time()-t0:.0f}s -> TSV rows appended (decision TBD)", flush=True)


# ── audits (HD012 report §4): buyability, min-fee vs lot size, entry / exit window rs (slippage model level) ──
def run_audit(leg_name: str, ref_trial: str | None = None) -> None:
    t0 = time.time()
    idx, cols, cp, pools, G, L, A = _load(leg_name)
    w = LEG_WINDOWS[leg_name]
    ref_trial = ref_trial or A_REF_OF_TAU[TAU_OF_LEG[leg_name]]
    src = pickle.load(open(scores_path(ref_trial), "rb"))
    s = src["reported_seed"]
    v = P.Variant(trial=ref_trial, leg=L.name, tau=TAU_OF_LEG[leg_name], repr="A", model="lgbm", label=LABEL, label_kind=KIND, c_bps=L.main,
                  selection="theta", k_target=L.k_max, scores=src["main_by_seed"][s], controls={})
    res = P.evaluate(L, v, G, seed=s, faces=("test",))
    T = res["per_face"]["test"]
    M_all = pd.concat([r["M"] for r in T])
    # (1) min-fee line vs lot size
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
            fs = (fee_side.loc[days] > P.FEE_BPS_FULL * disc / 1e4 * 1.001).where(M)
            floor_share.append(float(fs.sum().sum() / max(M.sum().sum(), 1)))
        rows.append({"lots": lots, "notional_med_TWD": int(np.nanmedian(notional.where(M_all).stack())),
                     "net_minfee_med": round(P.med(nets_f), 1), "net_minfee_folds": np.round(nets_f, 1).tolist(),
                     "share_actions_at_floor": round(P.med(floor_share), 3)})
    minfee_tab = pd.DataFrame(rows)
    # (2) buyability: entry VWAP distance to limit-up on the action subset
    prev = prev_close_panel(idx, cols)
    lu = pd.DataFrame(limit_up(prev.to_numpy()), index=idx, columns=cols)
    tick = pd.DataFrame(tick_size(lu.to_numpy()), index=idx, columns=cols)
    ent = cp[f"vwap_{w['entry']}"]
    dist_ticks = (lu - ent) / tick
    dist_pct = (lu / ent - 1.0) * 1e4
    brow = []
    for r in T:
        M = r["M"]
        d = dist_ticks.loc[M.index].where(M).stack()
        dp = dist_pct.loc[M.index].where(M).stack()
        net = (L.R - L.main / 1e4).loc[M.index].where(M).stack() * 1e4
        near = dp <= 100.0
        brow.append({"fold": r["fold"], "actions": int(M.sum().sum()), "dist_ticks_p10": round(float(d.quantile(0.1)), 1), "dist_ticks_med": round(float(d.median()), 1),
                     "share_within_1tick": round(float((d <= 1.0).mean()), 4), "share_within_1pct": round(float(near.mean()), 3),
                     "net_near_LU(<=1%)": round(float(net[near].mean()), 1) if near.any() else np.nan, "net_far": round(float(net[~near].mean()), 1)})
    buy_tab = pd.DataFrame(brow)
    pool_all = build_leg(leg_name, idx, cols, cp, pools, w4_pool=True).ok
    # (3) rs of the entry / exit windows: pool level vs action subset, and the overnight leg's windows on the same days
    dev_days = G.dev
    ok_dev = L.ok.loc[dev_days]

    def q(x: pd.Series) -> dict:
        x = x.dropna() * 1e4
        return {"p10": round(float(x.quantile(0.1)), 1), "p50": round(float(x.quantile(0.5)), 1), "mean": round(float(x.mean()), 1), "p90": round(float(x.quantile(0.9)), 1)}
    rs_rows = []
    for tag, panel_, mask in ((f"rs_{w['entry']} (entry) pool", cp[f"rs_{w['entry']}"], ok_dev), (f"rs_{w['exit']} (exit) pool", cp[f"rs_{w['exit']}"], ok_dev),
                              ("slip = 0.5(rs_e + rs_x) pool", L.slip, ok_dev),
                              (f"rs_{w['entry']} (entry) actions", cp[f"rs_{w['entry']}"], M_all), (f"rs_{w['exit']} (exit) actions", cp[f"rs_{w['exit']}"], M_all),
                              ("slip actions", L.slip, M_all),
                              ("overnight slip (rs_c10 + rs_c01(t+1))/2 pool, same days", 0.5 * (cp["rs_c10"] + cp["rs_c01"].shift(-1)), ok_dev)):
        rs_rows.append({"window": tag, **q(panel_.loc[mask.index].where(mask).stack())})
    rs_tab = pd.DataFrame(rs_rows)
    gross_pool = float((L.R.loc[dev_days].where(ok_dev)).stack().mean() * 1e4)
    lines = [f"# P4 audits on the {ref_trial} action subset — leg {L.name} (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
             f"> TEST face, reported seed {s}, theta abstention (K_max {L.k_max}); {int(M_all.sum().sum())} actions over 4 folds.", "",
             "## 1. Min-fee line vs lot size (design §2.3: per-side fee = max(notional × 0.1425 % × discount, 20 TWD); "
             f"{L.main:g} tier ⇒ discount {disc:.2f} ⇒ floor binds below notional {P.MIN_FEE_TWD / (P.FEE_BPS_FULL * disc / 1e4):,.0f} TWD)", "", md(minfee_tab), "",
             f"- reference: net@{L.main:g} (no floor) med {P.med([r[f'net@{L.main:g}'] for r in T]):+.1f}; 1-lot min-fee line in the TSV = {P.med([r['net_minfee'] for r in T]):+.1f}", "",
             f"## 2. Buyability (entry VWAP vwap_{w['entry']} vs limit-up; pool already excludes entry VWAP ≥ LU − 0.5 tick)", "",
             f"- pool cells removed by the buyability filter: {int(pool_all.sum().sum() - L.ok.sum().sum()):,} of {int(pool_all.sum().sum()):,} ({1 - L.ok.sum().sum() / pool_all.sum().sum():.2%})", "",
             md(buy_tab), "", f"- LU-entry share on the action subset: {P.med([r['lu_entry_pct'] for r in T]):.4f} (should be 0)", "",
             "## 3. Entry / exit window rs (bps; the slippage model = half the window range): pool level (DEV) vs the action subset", "",
             md(rs_tab), "",
             f"- pool mean gross R on DEV {gross_pool:+.1f} bps; action-subset slip line in the TSV = {P.med([r['net_slip'] for r in T]):+.1f} (net@{L.main:g} {P.med([r[f'net@{L.main:g}'] for r in T]):+.1f})", "",
             f"({time.time()-t0:.0f}s)"]
    os.makedirs(REPORTS, exist_ok=True)
    out = os.path.join(REPORTS, f"hd_p4_audit_{leg_name}_tables.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines), flush=True)


# ── gate after HD012 / HD013 ───────────────────────────────────────────────
def gate() -> int:
    t = pd.read_csv(TSV, sep="\t", dtype=str)
    verdict = []
    for tr in ("HD012", "HD013"):
        r = t[t.trial == tr]
        if r.empty:
            print(f"[gate] {tr} row missing -> cannot gate"); return 2
        r = r.iloc[-1]
        ic, jp = float(r.rank_ic_med), float(r.junk_p95_ic) if r.junk_p95_ic != "-" else np.nan
        dead = (ic <= 0) or (np.isfinite(jp) and ic <= jp)
        verdict.append(dead)
        print(f"[gate] {tr}: rank-IC {ic:+.4f} junk p95 {jp:+.4f} net@43.5 {r.net_main_med} stage {r.ladder_stage} -> {'DEAD' if dead else 'alive'}")
    if all(verdict):
        print("[gate] both A-layer intraday trials have rank-IC <= 0 or <= junk p95 (W4 reversal reproduced) -> STOP, ask the user before HD014-HD017")
        return 1
    print("[gate] at least one tau alive -> HD014 / HD015 may run")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", choices=list(TRIALS))
    ap.add_argument("--spec", help="JSON spec for HD016 / HD017 (or to override a preregistered spec; the report must then say so)")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--leg", default="intraday_0930", choices=list(LEG_WINDOWS), help="--audit leg")
    ap.add_argument("--ref", help="--audit: trial whose action subset is audited (default: the tau's A-layer reference)")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--junk", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--skip-pseudo", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="timing only, writes nothing")
    ap.add_argument("--fast", action="store_true", help="with --smoke: 30 / 10 trees so the whole train -> evaluate -> report path runs in minutes")
    a = ap.parse_args()
    if a.smoke and a.fast:
        from tools.tw_handbook_dl import train_gbdt
        train_gbdt.LGB_BASE["n_estimators"], train_gbdt.FIXED_TREES = 30, 10
    if a.gate:
        sys.exit(gate())
    if a.audit:
        run_audit(a.leg, a.ref)
        return
    if not a.trial:
        ap.error("--trial, --audit or --gate required")
    spec = json.loads(a.spec) if a.spec else TRIALS[a.trial]
    if spec is None:
        ap.error(f"{a.trial} has no preregistered spec: pass --spec (fixed with the user after the HD012/HD013 gate)")
    seeds = tuple(int(s) for s in a.seeds.split(","))
    if spec["mode"] == "train":
        run_train(a.trial, spec, a.junk, seeds, a.skip_pseudo, a.smoke)
    elif spec["mode"] == "seq":
        run_seq(a.trial, spec, a.junk, seeds, a.skip_pseudo, a.smoke)
    elif spec["mode"] == "reeval":
        run_reeval(a.trial, spec, a.skip_pseudo)
    else:
        ap.error(f"unknown mode {spec['mode']}")


if __name__ == "__main__":
    main()
