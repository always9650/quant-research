"""TWD-DAT-005 S3 (T2, ML refit) -- group `tail`: L-TSM01, L-TSM02, L-TSM03, L-TSM04 (lgbm leg).

All four readings come out of ONE `tools/tw_strong_move/g2_tail_clf.py:main()` run, so one
(pool arm, seed) pass here yields all four:

  L-TSM04 lgbm  main arm (LightGBM, q=2% tail label) inner-val 4-fold median net   (+12.5)
  L-TSM02       per-trade net q1, main vs carrier_mom20                            (-1,430 vs -1,345)
  L-TSM03       main per-fold net vs its own circular-roll null p95 (f3 +37.0 vs +42.4)
  L-TSM01       positive_control 4-fold median net vs carrier_mom20                (+14.8 vs +15.3)

Seed semantics (HH-830 method, design.md §7.6): seed s in 0..19 enters ONLY as LightGBM
`random_state=s` (main and positive-control fits). The numpy rng stays the original `--seed 0`
stream, so the positive-control label noise is the published draw sequence.

Pool injection (K4: nothing under tools/ or modules/ is edited): `ok` is built here with
`common.pool_mask(p, ex, "aprime", fixes=F)` (old = (), full = POOL_FIXES) and fed through
main()'s own functions (build_features, rank_frames, labels, stack_all, Slice, fit, score_panel,
econ, prec_at_k) in main()'s order. The old pool is asserted bit-equal to the script's pool line
(s2_g2.pools). Inputs: the pinned (p, ex) of s1_census.load_inputs (same as S2's L-TSM04 mom20 leg,
which reproduced the published carrier).

Runtime cut, every reading bit-identical: the arms that feed no S3 reading (label_q0.01/0.05,
cost-tier ladder, fixed_tree, label_shuffle x2, junk x20, random-k null) are not fitted/evaluated,
but the numpy rng is advanced exactly as main() advances it before the positive control of each
fold and between folds:
  carrier econ(boot=True) -> main econ(boot=True) -> label-shuffle permutation of tr then va
  (the same groupby/apply call) -> [positive control: rng.normal(len(tr)), rng.normal(len(va))]
  -> junk: per draw rng.random((len(tr), 11)), rng.random((len(va), 11)), then for the day
  feature rng.random(n_tr_days), rng.random(n_va_days).
econ(boot=False), prec_at_k and LightGBM never touch the numpy rng.

    uv run python autoresearch/tw_pool_fix_triage/tools/s3_tail.py run --arm old --seeds 0-1
    uv run python autoresearch/tw_pool_fix_triage/tools/s3_tail.py run --arm full --seeds 0-19
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

from s1_census import CAMPAIGN, OUT_DIR, SCRATCH  # noqa: E402
from s2_g2 import POOL_VARIANTS, code_hash, inputs, pools  # noqa: E402

LESSONS = ("L-TSM01", "L-TSM02", "L-TSM03", "L-TSM04")
S3_DIR = os.path.join(SCRATCH, "s3")
RNG_SEED = 0                       # g2_tail_clf --seed 0: the published numpy stream
PUB_TAIL_TSV = os.path.join(ROOT, "autoresearch", "tw_stock_strong_move", "reports", "g2_tail_clf.tsv")


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def out_path(lesson: str, arm: str, seed: int) -> str:
    return os.path.join(OUT_DIR, f"s3_{lesson}_{arm}_s{seed:02d}.json")


class Prep:
    """main()'s pool-dependent set-up (:244-262) for one pool arm; seed-independent."""

    def __init__(self, p, ex, ok):
        from tools.tw_strong_move import g2_tail_clf as g2t
        from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, signals
        from tools.tw_xsec.folds import dev_index, folds
        from tools.tw_xsec.g1_baselines import flags
        self.H, self.k = g2t.MAIN_H, g2t.MAIN_K
        unbuy = flags(p, ex)["unbuyable"]
        self.dev = dev = dev_index(p.adj_close.index)
        self.F = folds(len(dev), g2t.PURGE)
        R = fwd_ret(ex["vwpc"], p.adj_close, self.H)
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        raw = g2t.build_features(p, ex, ok)
        self.feat = g2t.rank_frames(raw, ok)
        self.Y, _ = g2t.labels(R, ok)
        self.D = g2t.stack_all(self.feat, self.Y, dev)
        self.carrier_sig = signals(p, ex, same_track=False)[g2t.CARRIER]
        iv_days = [dev[f.inner_val] for f in self.F]
        self.SL = [g2t.Slice(p, ex, ok, unbuy, R, day_ok,
                             d[day_ok.reindex(d).fillna(False).to_numpy()], self.H) for d in iv_days]


def one_seed(P: Prep, seed: int, proba_out: str | None) -> dict:
    """main()'s fold loop for the main / carrier / roll / positive-control arms at LightGBM seed."""
    from tools.tw_strong_move import g2_tail_clf as g2t
    from tools.tw_xsec.common import PRIMARY_COST_BPS
    FEATS, Q = list(g2t.FEATS), g2t.Q_MAIN
    H, k, dev, D = P.H, P.k, P.dev, P.D
    rng = np.random.default_rng(RNG_SEED)
    y_main = P.Y[Q]
    r = {a: {"net": [], "prec": []} for a in ("main", "carrier", "positive_control")}
    r["main"]["best_iter"], r["positive_control"]["best_iter"] = [], []
    roll95, sel_vol, car_sel_vol, main_trades, car_trades, imp, fit_s = [], [], [], [], [], {}, []
    for i, f in enumerate(P.F):
        S = P.SL[i]
        tr = D.loc[dev[f.inner_train][0]:dev[f.inner_train][-1]]
        va = D.loc[S.days[0]:S.days[-1]]
        Xtr, Xva = tr[FEATS], va[FEATS]
        # carrier (rng: boot)
        cv, _, _, cM, ccf = g2t.econ(P.carrier_sig, S, k, H, rng, boot=True)
        cp, _ = g2t.prec_at_k(P.carrier_sig, S, y_main, k)
        r["carrier"]["net"].append(cv)
        r["carrier"]["prec"].append(cp)
        car_trades.append((ccf["gross"] - (PRIMARY_COST_BPS / 1e4 + ccf["slip"])
                           * (1.0 - ccf["roll"].astype(float))).loc[S.days])
        car_sel_vol.append(float(P.feat["vol20"].reindex(index=S.days, columns=S.cols)
                                 .where(cM.loc[S.days]).stack().mean()))
        # main arm (rng: boot)
        t = time.time()
        m = g2t.fit(Xtr, tr[f"y{Q}"].astype(int), Xva, va[f"y{Q}"].astype(int), seed)
        fit_s.append(round(time.time() - t, 2))
        sc = g2t.score_panel(m, va, S.sl, S.cols)
        if i == 0 and proba_out:
            np.save(proba_out, m.predict_proba(Xva)[:, 1])
        v, _, _, M, cf = g2t.econ(sc, S, k, H, rng, boot=True)
        pr, _ = g2t.prec_at_k(sc, S, y_main, k)
        r["main"]["net"].append(v)
        r["main"]["prec"].append(pr)
        r["main"]["best_iter"].append(int(m.best_iteration_ or g2t.LGB_PARAMS["n_estimators"]))
        for nm, g in zip(FEATS, m.booster_.feature_importance("gain")):
            imp[nm] = imp.get(nm, 0.0) + float(g)
        main_trades.append((cf["gross"] - (PRIMARY_COST_BPS / 1e4 + cf["slip"])
                            * (1.0 - cf["roll"].astype(float))).loc[S.days])
        sc_dev = g2t.score_panel(m, D, dev, S.cols)
        rv = [g2t.econ(pd.DataFrame(np.roll(sc_dev.to_numpy(), off, axis=0), index=dev,
                                    columns=S.cols), S, k, H, rng)[0] for off in g2t.ROLL_OFFSETS]
        roll95.append(float(np.percentile(rv, 95)))
        sel_vol.append(float(P.feat["vol20"].reindex(index=S.days, columns=S.cols)
                             .where(M.loc[S.days]).stack().mean()))
        # label-shuffle tripwire: only its rng draws (main() :344-346)
        perm = lambda z: pd.Series(rng.permutation(z.to_numpy()), index=z.index)  # noqa: E731
        tr[f"y{Q}"].groupby(level=0, group_keys=False).apply(perm)
        va[f"y{Q}"].groupby(level=0, group_keys=False).apply(perm)
        # positive control (main() :354-366)
        z = (0.6 * tr.mom20 + 0.4 * tr.volsurge
             + 0.10 * pd.Series(rng.normal(size=len(tr)), index=tr.index))
        zv = (0.6 * va.mom20 + 0.4 * va.volsurge
              + 0.10 * pd.Series(rng.normal(size=len(va)), index=va.index))
        ypc = z.groupby(level=0).rank(pct=True).ge(1 - Q)
        ypc_v = zv.groupby(level=0).rank(pct=True).ge(1 - Q)
        t = time.time()
        mpc = g2t.fit(Xtr, ypc.astype(int), Xva, ypc_v.astype(int), seed)
        fit_s.append(round(time.time() - t, 2))
        spc = g2t.score_panel(mpc, va, S.sl, S.cols)
        ypc_panel = ypc_v.unstack("sym").reindex(index=S.days, columns=S.cols)
        vpc, _, _, _, _ = g2t.econ(spc, S, k, H, rng)
        ppc, _ = g2t.prec_at_k(spc, S, ypc_panel, k)
        r["positive_control"]["net"].append(vpc)
        r["positive_control"]["prec"].append(ppc)
        r["positive_control"]["best_iter"].append(int(mpc.best_iteration_ or g2t.LGB_PARAMS["n_estimators"]))
        # junk arm: only its rng draws (main() :368-378), default --junk 20
        n_tr_d = tr.index.get_level_values(0).nunique()
        n_va_d = va.index.get_level_values(0).nunique()
        for _ in range(20):
            rng.random((len(tr), len(FEATS)))
            rng.random((len(va), len(FEATS)))
            for _c in g2t.DAY_FEATS:
                rng.random(n_tr_d)
                rng.random(n_va_d)
    med = lambda a: float(np.median(np.asarray(a, dtype=float)))  # noqa: E731
    ts, cs = pd.concat(main_trades).sort_index().stack(), pd.concat(car_trades).sort_index().stack()
    tot = sum(imp.values()) or 1.0
    main_n, roll = np.asarray(r["main"]["net"]), np.asarray(roll95)
    return {
        "main_folds": r["main"]["net"], "main_med": med(r["main"]["net"]),
        "main_prec": r["main"]["prec"], "main_best_iter": r["main"]["best_iter"],
        "carrier_folds": r["carrier"]["net"], "carrier_med": med(r["carrier"]["net"]),
        "carrier_prec": r["carrier"]["prec"],
        "pc_folds": r["positive_control"]["net"], "pc_med": med(r["positive_control"]["net"]),
        "pc_prec": r["positive_control"]["prec"], "pc_prec_med": med(r["positive_control"]["prec"]),
        "pc_best_iter": r["positive_control"]["best_iter"],
        "roll95_folds": roll95, "main_gt_roll95": int((main_n > roll).sum()),
        "q1_main_bps": float(ts.quantile(.25) * 1e4), "q1_carrier_bps": float(cs.quantile(.25) * 1e4),
        "n_trades_main": int(len(ts)),
        "gain_share": {nm: g / tot for nm, g in sorted(imp.items(), key=lambda z: -z[1])},
        "sel_vol20_rank_model": float(np.mean(sel_vol)), "sel_vol20_rank_carrier": float(np.mean(car_sel_vol)),
        "fit_s": fit_s,
    }


def readings(x: dict) -> dict:
    """Per-lesson decisive readings (registry delta_def operands)."""
    return {
        "L-TSM04": {"B_main_med": x["main_med"], "A_carrier_med": x["carrier_med"],
                    "A_minus_B": x["carrier_med"] - x["main_med"]},
        "L-TSM02": {"q1_main_bps": x["q1_main_bps"], "q1_carrier_bps": x["q1_carrier_bps"],
                    "q1_main_minus_carrier": x["q1_main_bps"] - x["q1_carrier_bps"],
                    "gain_vol20": x["gain_share"].get("vol20"),
                    "sel_vol20_rank_model": x["sel_vol20_rank_model"]},
        "L-TSM03": {"main_f3": x["main_folds"][2], "roll95_f3": x["roll95_folds"][2],
                    "main_minus_roll95_f3": x["main_folds"][2] - x["roll95_folds"][2],
                    "main_minus_roll95_folds": [a - b for a, b in zip(x["main_folds"], x["roll95_folds"])],
                    "n_folds_pass": x["main_gt_roll95"]},
        "L-TSM01": {"pc_med": x["pc_med"], "carrier_med": x["carrier_med"],
                    "pc_minus_carrier": x["pc_med"] - x["carrier_med"],
                    "pc_minus_main": x["pc_med"] - x["main_med"], "pc_prec_med": x["pc_prec_med"]},
    }


def run(arm: str, seeds: list[int], force: bool) -> None:
    t_all = time.time()
    todo = [s for s in seeds if force or not all(os.path.exists(out_path(L, arm, s)) for L in LESSONS)]
    if not todo:
        print(f"{arm}: all seeds already written")
        return
    os.makedirs(S3_DIR, exist_ok=True)
    p, ex, manifest = inputs()
    ok = pools(p, ex, names=("old",) if arm == "old" else ("old", arm))[arm]
    t = time.time()
    P = Prep(p, ex, ok)
    prep_s = round(time.time() - t, 1)
    print(f"{arm}: prep {prep_s}s | rows {len(P.D):,}", flush=True)
    ch = code_hash(__file__)
    pv = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
    for s in todo:
        t = time.time()
        x = one_seed(P, s, os.path.join(S3_DIR, f"tail_{arm}_s{s:02d}_proba.npy"))
        rd = readings(x)
        for L in LESSONS:
            rec = {"campaign_id": CAMPAIGN, "stage": "S3", "lesson": L,
                   **({"leg": "lgbm"} if L == "L-TSM04" else {}), "arm": arm,
                   "pool_fixes": list(POOL_VARIANTS[arm]), "seed": s,
                   "seed_semantics": "LightGBM random_state=seed (main + positive control); numpy rng = original --seed 0",
                   "reading": rd[L], "run": x, "prep_s": prep_s, "runtime_s": round(time.time() - t, 1),
                   **ch, "data_manifest_hash": manifest, "platform_version": pv,
                   "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
            with open(out_path(L, arm, s), "w") as fh:
                json.dump(rec, fh, indent=1, ensure_ascii=False, default=float)
        print(f"{arm} s{s:02d} {time.time()-t:.0f}s | main {x['main_med']:+.2f} {np.round(x['main_folds'], 1)} "
              f"| carrier {x['carrier_med']:+.2f} | pc {x['pc_med']:+.2f} | q1 {x['q1_main_bps']:+.0f}/"
              f"{x['q1_carrier_bps']:+.0f} | roll95 {np.round(x['roll95_folds'], 1)} | fit max {max(x['fit_s'])}s",
              flush=True)
    print(f"{arm}: done {time.time()-t_all:.0f}s")


def check_k1() -> dict:
    """seed-0 old vs the published g2_tail_clf.tsv (4 dp) and the report's print precision."""
    pub = pd.read_csv(PUB_TAIL_TSV, sep="\t")
    folds = lambda a: pub[pub.arm == a].sort_values("fold").net.to_numpy()  # noqa: E731
    x = json.load(open(out_path("L-TSM04", "old", 0)))["run"]
    out = {}
    for key, arm in (("main_folds", "main"), ("carrier_folds", "carrier_mom20"),
                     ("pc_folds", "positive_control"), ("roll95_folds", "null_roll_p95")):
        out[key] = {"old_s00": [round(v, 4) for v in x[key]], "published_tsv": list(folds(arm)),
                    "match_4dp": bool(np.allclose(np.round(x[key], 4), folds(arm), atol=1e-4, rtol=0))}
    for key, pubv, prec in (("main_med", 12.5, 0.1), ("pc_med", 14.8, 0.1), ("carrier_med", 15.3, 0.1),
                            ("q1_main_bps", -1430, 1), ("q1_carrier_bps", -1345, 1)):
        out[key] = {"old_s00": x[key], "published": pubv, "reproduced": bool(abs(x[key] - pubv) <= prec / 2 + 1e-12)}
    out["roll95_f3"] = {"old_s00": x["roll95_folds"][2], "published": 42.4,
                        "reproduced": bool(abs(x["roll95_folds"][2] - 42.4) <= 0.05)}
    out["main_f3"] = {"old_s00": x["main_folds"][2], "published": 37.0,
                      "reproduced": bool(abs(x["main_folds"][2] - 37.0) <= 0.05)}
    p0 = np.load(os.path.join(S3_DIR, "tail_old_s00_proba.npy"))
    p1_path = os.path.join(S3_DIR, "tail_old_s01_proba.npy")
    if os.path.exists(p1_path):
        out["determinism_max_abs_diff_s0_s1"] = float(np.max(np.abs(p0 - np.load(p1_path))))
    print(json.dumps(out, indent=1, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_run = sub.add_parser("run")
    a_run.add_argument("--arm", choices=("old", "full"), required=True)
    a_run.add_argument("--seeds", default="0-19")
    a_run.add_argument("--force", action="store_true")
    sub.add_parser("k1")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.arm, parse_seeds(a.seeds), a.force)
    else:
        check_k1()


if __name__ == "__main__":
    main()
