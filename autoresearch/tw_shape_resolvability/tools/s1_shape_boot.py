"""TWD-DAT-006 S1: sampling distribution of the L-TSM06 mom60 x breadth quintile staircase.

design.md §7. Per arm (aprime pool, fixes=() vs fixes=POOL_FIXES, both spelled out), the
daily (breadth, mom60 top-10 entry-day cohort net) series is built with the functions of
`autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py` verbatim, then:

  K1  point estimate reproduces the published quintile means (old: stageA_k1.tsv,
      full: TWD-DAT-005 S2 stageA_k1_full.tsv), |diff| <= 1 bps on Q3/Q4, neg steps 3 / 2;
  S1  moving-block bootstrap over trading days (L=20, B=1000, rng 946), re-qcut each
      replicate -> P(neg steps >= 3), Q3->Q4 step 90% CI;
  K2  P_old < 0.5 -> stop after the old arm.

Report-only (design §7.5): L=10/40, per-step CIs, Spearman CI, paired diff, other faces.
Nothing under tools/ or modules/ is edited.

    uv run python autoresearch/tw_shape_resolvability/tools/s1_shape_boot.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(CAMP, "..", ".."))
TRIAGE = os.path.join(ROOT, "autoresearch", "tw_pool_fix_triage", "tools")
for d in (ROOT, TRIAGE):
    if d not in sys.path:
        sys.path.insert(0, d)

import tools.tw_xsec.common as common  # noqa: E402
from s2_g2 import SCRIPTS, inputs, sha256_file  # noqa: E402

import autoresearch.tw_breadth_sizing.tools.s1_k1_feasibility as s1k1  # noqa: E402
from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, signals, top_k  # noqa: E402
from tools.tw_strong_move.g1_rules import cohort_frames, day_net  # noqa: E402
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g1_baselines import flags  # noqa: E402

CAMPAIGN = "TWD-DAT-006"
CARRIER, FACE = "mom60", "dev_all"
FULL_FIXES = ("turnover_raw", "floor_raw_prev", "lock_same_track")
ARMS = {"old": (), "full": FULL_FIXES}
L_MAIN, L_SENS, B, SEED = 20, (10, 40), 1000, 946
P_LO, P_HI, K2_MIN = 0.3, 0.8, 0.5
TOL_BPS = 1.0
REF = {"old": os.path.join(ROOT, "autoresearch", "tw_breadth_sizing", "reports", "stageA_k1.tsv"),
       "full": os.path.expanduser("~/.cache/twd_dat005/s2_bsz/stageA_k1_full.tsv")}
REF_NEG = {"old": 3, "full": 2}
OUT_DIR = os.path.join(CAMP, "t0")


def neg_steps(q) -> int:
    """s2_bsz.neg_steps verbatim."""
    return int(sum(b < a for a, b in zip(q[:-1], q[1:])))


def arm_series(p, ex, fixes) -> dict:
    """{face: DataFrame(net, b)} for the mom60 carrier -- s1k1.main() lines, pool explicit."""
    ok = common.pool_mask(p, ex, "aprime", fixes=fixes)
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), s1k1.PURGE)
    iv = dev[np.concatenate([np.arange(len(dev))[f.inner_val] for f in F])].sort_values()
    R = fwd_ret(ex["vwpc"], p.adj_close, s1k1.MAIN_H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    b = s1k1.breadth_series(p, ex, ok)
    u = s1k1.causal_u(b)
    b_dev = b.reindex(dev).dropna()
    w_valid = u.reindex(dev).dropna().index
    M = top_k(signals(p, ex, same_track=False)[CARRIER], ok, s1k1.MAIN_K) & day_ok.to_numpy()[:, None]
    cf = cohort_frames(R, M, s1k1.MAIN_H, ex["rspc"], unbuy)
    s = day_net(cf, common.COST_TIERS["no_discount"], True, True)
    faces = {"dev_all": b_dev.index, "dev_wvalid": w_valid, "inner_val": iv.intersection(w_valid)}
    out = {}
    for fname, idx in faces.items():
        _, dg = s1k1.quintile_table(s.reindex(idx), b.reindex(idx), f"{CARRIER}/{fname}")
        d = pd.DataFrame({"net": s.reindex(idx), "b": b.reindex(idx)}).dropna().sort_index()
        out[fname] = {"d": d, "q_bps": dg["q_bps"], "spearman": dg["spearman"]}
    return out


def k1_check(arm: str, q_bps: list) -> dict:
    ref = pd.read_csv(REF[arm], sep="\t")
    ref = ref[(ref.carrier == CARRIER) & (ref.face == FACE)].sort_values("q").bps.tolist()
    diff = [a - r for a, r in zip(q_bps, ref)]
    ok = (len(ref) == 5 and abs(diff[2]) <= TOL_BPS and abs(diff[3]) <= TOL_BPS
          and neg_steps(q_bps) == REF_NEG[arm])
    return {"pass": bool(ok), "ref_file": os.path.relpath(REF[arm], ROOT) if arm == "old" else REF[arm],
            "ref_sha256": sha256_file(REF[arm]), "ref_q_bps": ref, "q_bps": q_bps,
            "diff_bps": diff, "tol_bps_q3q4": TOL_BPS, "neg_steps": neg_steps(q_bps),
            "ref_neg_steps": REF_NEG[arm]}


def block_idx(n: int, L: int, rng) -> np.ndarray:
    nb = -(-n // L)
    st = rng.integers(0, n - L + 1, size=(B, nb))
    return (st[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def boot(d: pd.DataFrame, idx: np.ndarray, with_rho: bool) -> dict:
    net, b = d.net.to_numpy(), d.b.to_numpy()
    Q = np.full((len(idx), 5), np.nan)
    rho = np.full(len(idx), np.nan)
    for i, ix in enumerate(idx):
        q = pd.qcut(b[ix], 5, labels=False, duplicates="drop")
        if np.unique(q).size < 5:
            continue
        Q[i] = np.bincount(q, weights=net[ix], minlength=5) / np.bincount(q, minlength=5) * 1e4
        if with_rho:
            rho[i] = spearmanr(b[ix], net[ix]).statistic
    valid = ~np.isnan(Q).any(axis=1)
    return {"Q": Q, "rho": rho, "valid": valid}


def summarize(r: dict) -> dict:
    Q, v = r["Q"][r["valid"]], r["valid"]
    steps = np.diff(Q, axis=1)
    neg = (steps < 0).sum(axis=1)
    ci = lambda x: [float(np.percentile(x, 5)), float(np.percentile(x, 95))]  # noqa: E731
    s34 = ci(steps[:, 2])
    out = {"n_valid": int(v.sum()), "n_invalid": int((~v).sum()),
           "P_neg_ge3": float((neg >= 3).mean()),
           "neg_steps_dist": {str(k): int((neg == k).sum()) for k in range(5)},
           "step34_ci90_bps": s34, "step34_median_bps": float(np.median(steps[:, 2])),
           "step34_ci_spans_0": bool(s34[0] < 0 < s34[1]),
           "steps_ci90_bps": {f"Q{i+1}->Q{i+2}": ci(steps[:, i]) for i in range(4)},
           "steps_median_bps": {f"Q{i+1}->Q{i+2}": float(np.median(steps[:, i])) for i in range(4)},
           "q_ci90_bps": [ci(Q[:, i]) for i in range(5)]}
    rho = r["rho"][v]
    if not np.isnan(rho).all():
        out["spearman_ci90"] = ci(rho)
    return out


def code_hash() -> dict:
    w = sha256_file(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head,
            "script_sha256": {k: sha256_file(os.path.join(ROOT, v)) for k, v in SCRIPTS.items()}}


def write(name: str, rec: dict, manifest: dict, t0: float) -> str:
    rec = {"campaign_id": CAMPAIGN, "stage": "S1", **rec, **code_hash(),
           "data_manifest_hash": manifest,
           "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
           "runtime_s": round(time.time() - t0, 1),
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    return path


def verdict(so: dict, sf: dict | None) -> str:
    if sf is None:
        return "K2 停：原形狀子句一開始就解析不了"
    po, pf = so["P_neg_ge3"], sf["P_neg_ge3"]
    if (P_LO <= po <= P_HI and P_LO <= pf <= P_HI
            and so["step34_ci_spans_0"] and sf["step34_ci_spans_0"]):
        return "成立"
    if po >= P_HI and pf <= P_LO:
        return "不成立"
    return "兩者之間"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    assert FULL_FIXES == tuple(common.POOL_FIXES), "POOL_FIXES drifted from the frozen literal"
    p, ex, manifest = inputs()
    S = {a: arm_series(p, ex, fx) for a, fx in ARMS.items()}
    print(f"series built {time.time()-t0:.0f}s", flush=True)

    k1 = {a: k1_check(a, S[a][FACE]["q_bps"]) for a in ARMS}
    for a in ARMS:
        print(f"K1 {a}: q {[round(x, 1) for x in k1[a]['q_bps']]} diff "
              f"{[round(x, 2) for x in k1[a]['diff_bps']]} neg {k1[a]['neg_steps']} pass {k1[a]['pass']}")
    if not all(k1[a]["pass"] for a in ARMS):
        for a in ARMS:
            write(f"s1_{a}.json", {"arm": a, "k1": k1[a], "stopped": "K1"}, manifest, t0)
        sys.exit("K1 failed -- stop (design §7.4)")

    dates = {a: S[a][FACE]["d"].index for a in ARMS}
    paired = dates["old"].equals(dates["full"])
    res, raw = {a: {} for a in ARMS}, {a: {} for a in ARMS}
    for a in ARMS:
        if a == "full" and res["old"][f"L{L_MAIN}"]["P_neg_ge3"] < K2_MIN:
            print("K2: P_old < 0.5 -- full-arm bootstrap not run")
            res["full"] = None
            break
        for L in (L_MAIN, *L_SENS):
            for fname in ("dev_all", "dev_wvalid", "inner_val"):
                if fname != FACE and L != L_MAIN:
                    continue
                d = S[a][fname]["d"]
                rng = np.random.default_rng(SEED)        # same seed per (arm, L, face): paired if same n
                r = boot(d, block_idx(len(d), L, rng), with_rho=(L == L_MAIN))
                key = f"L{L}" if fname == FACE else f"{fname}_L{L}"
                res[a][key] = summarize(r)
                raw[a][key] = r
                print(f"{a:4s} {key:14s} n={len(d)} P(neg>=3) {res[a][key]['P_neg_ge3']:.3f} "
                      f"Q3->Q4 CI90 {[round(x) for x in res[a][key]['step34_ci90_bps']]} "
                      f"| {time.time()-t0:.0f}s", flush=True)

    so = res["old"][f"L{L_MAIN}"]
    sf = res["full"][f"L{L_MAIN}"] if res["full"] else None
    v = verdict(so, sf)
    pair = None
    if sf is not None and paired:
        Qo, Qf = raw["old"][f"L{L_MAIN}"]["Q"], raw["full"][f"L{L_MAIN}"]["Q"]
        ok = ~(np.isnan(Qo).any(1) | np.isnan(Qf).any(1))
        no, nf = (np.diff(Qo[ok], axis=1) < 0).sum(1), (np.diff(Qf[ok], axis=1) < 0).sum(1)
        dstep = np.diff(Qf[ok], axis=1)[:, 2] - np.diff(Qo[ok], axis=1)[:, 2]
        pair = {"n": int(ok.sum()), "P_old_ge3_and_full_lt3": float(((no >= 3) & (nf < 3)).mean()),
                "P_full_ge3_and_old_lt3": float(((nf >= 3) & (no < 3)).mean()),
                "P_same_side": float(((no >= 3) == (nf >= 3)).mean()),
                "dstep34_ci90_bps": [float(np.percentile(dstep, 5)), float(np.percentile(dstep, 95))],
                "dstep34_median_bps": float(np.median(dstep)),
                "point_dstep34_bps": float((k1["full"]["q_bps"][3] - k1["full"]["q_bps"][2])
                                           - (k1["old"]["q_bps"][3] - k1["old"]["q_bps"][2]))}
    print(f"verdict: {v} | paired {paired} | pair {pair}")

    np.savez_compressed(os.path.join(OUT_DIR, "s1_boot_L20_dev_all.npz"),
                        **{f"{a}_Q": raw[a][f"L{L_MAIN}"]["Q"] for a in ARMS if raw[a]},
                        **{f"{a}_rho": raw[a][f"L{L_MAIN}"]["rho"] for a in ARMS if raw[a]})
    spec = {"carrier": CARRIER, "face": FACE, "pool_def": "aprime", "B": B, "L_main": L_MAIN,
            "L_sens": list(L_SENS), "seed": SEED, "paired_starts": paired,
            "bootstrap": "moving-block over trading days, (b, net) pairs, re-qcut per replicate"}
    for a, fx in ARMS.items():
        rec = {"arm": a, "fixes": list(fx), **spec, "n_days": len(S[a][FACE]["d"]),
               "date_range": [str(dates[a][0].date()), str(dates[a][-1].date())],
               "point": {f: {"q_bps": S[a][f]["q_bps"], "spearman": S[a][f]["spearman"],
                             "neg_steps": neg_steps(S[a][f]["q_bps"]), "n": len(S[a][f]["d"])}
                         for f in S[a]},
               "k1": k1[a], "boot": res[a], "stopped": ("K2" if res[a] is None else None)}
        print("wrote", write(f"s1_{a}.json", rec, manifest, t0))
    print("wrote", write("s1_summary.json",
                         {"verdict": v, "rule": "design §7.3", "P_old": so["P_neg_ge3"],
                          "P_full": sf["P_neg_ge3"] if sf else None,
                          "step34_ci90_old": so["step34_ci90_bps"],
                          "step34_ci90_full": sf["step34_ci90_bps"] if sf else None,
                          "paired": pair, **spec}, manifest, t0))


if __name__ == "__main__":
    main()
