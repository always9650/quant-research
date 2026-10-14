"""TWD-DAT-005 S3 (T2) -- D1 grading of the 20-seed paired deltas (design.md §7.6).

Reads t0/s3_<lesson>_<arm>_s<NN>.json (written by s3_tail.py / s3_xsec.py), and per lesson:

  X_s(arm)   decisive operand of the registry delta_def (a comparison difference where the
             registry compares against another arm; e.g. L-TSM04 X = mom20 - LightGBM)
  Delta_s    = X_s(full) - X_s(old), s = 0..19;  Delta = median_s Delta_s
  same_sign  = #{s : sign(Delta_s) = sign(Delta)}  (Delta_s = 0 not counted)
  separable  = same_sign >= 15  and  |Delta| >= 0.25 m      (else 「不可分離」, never 「翻」)
  sigma_seed = std_s(X_s(old), ddof=1); sigma_seed >= m -> 「原讀數單種子不可讀」 (listed apart)
  signal     = the registry signal evaluated on the seed-median X of each arm (and the per-seed
               flip count, reported only); separable lessons grade 穩 / 動搖 / 翻 by |Delta| vs m
               and the signal.
  determinism: max |predict_proba(seed 0) - predict_proba(seed 1)| on the old arm; = 0 -> T1
               (seed 0 only), reported in the json.
  K1         : seed-0 old vs the published value (half a print unit); fails -> 「無法重現」, no Delta.

Writes t0/s3_summary.json and prints the table that reports/s3_t2.md is built from.

    uv run python autoresearch/tw_pool_fix_triage/tools/s3_report.py
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

from s1_census import CAMPAIGN, OUT_DIR, SCRATCH  # noqa: E402

S3_DIR = os.path.join(SCRATCH, "s3")
N_SEEDS = 20

# lesson -> operand X, published value(s) for K1, m, signal(X_old_med, X_full_med, rec) -> holds?
SPEC = {
    "L-TSM04": dict(
        leg="lgbm", m=2.8, unit="pp/yr", proba="tail",
        X=lambda r: r["reading"]["A_carrier_med"] - r["reading"]["B_main_med"],
        k1=lambda r: [(r["reading"]["B_main_med"], 12.5, 0.1), (r["reading"]["A_carrier_med"], 15.3, 0.1)],
        signal="mom20 median net > LightGBM main median net (X > 0)",
        holds=lambda X, recs: X > 0),
    "L-TSM02": dict(
        m=85.0, unit="bps/trade", proba="tail",
        X=lambda r: r["reading"]["q1_main_minus_carrier"],
        k1=lambda r: [(r["reading"]["q1_main_bps"], -1430, 1), (r["reading"]["q1_carrier_bps"], -1345, 1)],
        signal="main per-trade q1 < carrier q1 (X < 0)",
        holds=lambda X, recs: X < 0),
    "L-TSM03": dict(
        m=5.4, unit="pp/yr", proba="tail",
        X=lambda r: r["reading"]["main_minus_roll95_f3"],
        k1=lambda r: [(r["reading"]["main_f3"], 37.0, 0.1), (r["reading"]["roll95_f3"], 42.4, 0.1),
                      (r["reading"]["n_folds_pass"], 1, 1)],
        signal="folds with main > own roll-null p95 <= 1 of 4 (seed-median per-fold main - roll95)",
        holds=lambda X, recs: int((np.median([r["reading"]["main_minus_roll95_folds"] for r in recs],
                                             axis=0) > 0).sum()) <= 1),
    "L-TSM01": dict(
        m=0.5, unit="pp/yr", proba="tail",
        X=lambda r: r["reading"]["pc_minus_carrier"],
        k1=lambda r: [(r["reading"]["pc_med"], 14.8, 0.1), (r["reading"]["carrier_med"], 15.3, 0.1)],
        signal="positive_control median net <= carrier_mom20 median net (X <= 0)",
        holds=lambda X, recs: X <= 0),
    "L-TWX06": dict(
        m=0.18, unit="× (hit@1 multiple)", proba="L-TWX06",
        X=lambda r: r["decisive"],
        k1=lambda r: [(r["decisive"], 1.12, 0.01)],
        signal="xboard100 inner-val hit@1 multiple < 1.30× (X < 1.30)",
        holds=lambda X, recs: X < 1.30),
    "L-TWX07": dict(
        m=0.8, unit="pp (ann %)", proba="L-TWX07",
        X=lambda r: r["decisive"],
        k1=lambda r: [(r["decisive"], -0.8, 0.1)],
        signal="no hedge arm with seed-median ΔQ1 > 0 and Δmed >= -15.6, and no rank-ize N=60/N=100 "
               "seed-median per-fold Δ all >= 0",
        holds=lambda X, recs: not _twx07_flip(recs)),
    "L-TWX05": dict(
        m=0.0471, unit="AUC", proba="L-TWX05",
        X=lambda r: r["decisive"],
        k1=lambda r: [(r["reading"]["auc_Ap_med"], 0.6793, 0.0001), (r["reading"]["auc_A_med"], 0.7332, 0.0001)],
        signal="AUC_A(408) - AUC_A' > 0.0068 (A four-fold IQR)",
        holds=lambda X, recs: X > 0.0068),
}


def _twx07_flip(recs: list[dict]) -> bool:
    """L-TWX07 registry signal on seed medians (one rec = a single seed)."""
    sig = [r["signal"] for r in recs]
    for arm in sig[0]["hedge_arms"]:
        dq1 = float(np.median([s["hedge_arms"][arm]["dq1"] for s in sig]))
        dmed = float(np.median([s["hedge_arms"][arm]["dmed"] for s in sig]))
        if dq1 > 0 and dmed >= -15.6:
            return True
    for n in sig[0]["rank_minus_base"]:
        if (np.median([s["rank_minus_base"][n] for s in sig], axis=0) >= 0).all():
            return True
    return False


def load(lesson: str, arm: str) -> dict[int, dict]:
    out = {}
    for f in sorted(glob.glob(os.path.join(OUT_DIR, f"s3_{lesson}_{arm}_s[0-9][0-9].json"))):
        r = json.load(open(f))
        out[int(r["seed"])] = r
    return out


def determinism(tag: str) -> float | None:
    p0, p1 = (os.path.join(S3_DIR, f"{tag}_old_s{s:02d}_proba.npy") for s in (0, 1))
    if not (os.path.exists(p0) and os.path.exists(p1)):
        return None
    return float(np.max(np.abs(np.load(p0) - np.load(p1))))


def grade_lesson(lesson: str, sp: dict) -> dict:
    old, full = load(lesson, "old"), load(lesson, "full")
    seeds = sorted(set(old) & set(full))
    res = {"lesson": lesson, **({"leg": sp["leg"]} if "leg" in sp else {}), "m": sp["m"], "m_unit": sp["unit"],
           "signal_def": sp["signal"], "n_seeds_old": len(old), "n_seeds_full": len(full), "seeds_paired": seeds}
    if 0 not in old:
        return {**res, "grade": "未測", "reason": "no seed-0 old run"}
    k1 = [{"old_s00": float(v), "published": pub, "tol": prec / 2,
           "reproduced": bool(abs(v - pub) <= prec / 2 + 1e-12)} for v, pub, prec in sp["k1"](old[0])]
    res["k1"] = k1
    res["determinism_max_abs_diff_s0_s1"] = determinism(sp["proba"])
    if not all(c["reproduced"] for c in k1):
        return {**res, "grade": "無法重現"}
    if res["determinism_max_abs_diff_s0_s1"] == 0.0:
        seeds = [0] if 0 in full else []
    if not seeds:
        return {**res, "grade": "未測", "reason": "no paired seeds"}
    Xo = np.array([sp["X"](old[s]) for s in seeds], dtype=float)
    Xf = np.array([sp["X"](full[s]) for s in seeds], dtype=float)
    d = Xf - Xo
    med = float(np.median(d))
    same = int(np.sum(np.sign(d) == np.sign(med))) if med != 0 else 0
    sigma = float(np.std(Xo, ddof=1)) if len(Xo) > 1 else None
    hold_old = bool(sp["holds"](float(np.median(Xo)), [old[s] for s in seeds]))
    hold_full = bool(sp["holds"](float(np.median(Xf)), [full[s] for s in seeds]))
    per_seed_flip = int(sum(bool(sp["holds"](float(xo), [old[s]])) != bool(sp["holds"](float(xf), [full[s]]))
                            for s, xo, xf in zip(seeds, Xo, Xf)))
    deterministic = len(seeds) == 1
    separable = deterministic or (same >= 15 and abs(med) >= 0.25 * sp["m"])
    flipped = hold_old != hold_full
    if not separable:
        g = "不可分離"
    elif flipped or abs(med) >= sp["m"]:
        g = "翻"
    else:
        g = "穩" if abs(med) < 0.25 * sp["m"] else "動搖"
    res.update({
        "X_old": Xo.tolist(), "X_full": Xf.tolist(), "delta_s": d.tolist(),
        "delta_median": med, "delta_q1": float(np.percentile(d, 25)), "delta_q3": float(np.percentile(d, 75)),
        "same_sign": same, "X_old_median": float(np.median(Xo)), "X_full_median": float(np.median(Xf)),
        "sigma_seed_old": sigma, "single_seed_unreadable": bool(sigma is not None and sigma >= sp["m"]),
        "signal_holds_old": hold_old, "signal_holds_full": hold_full, "signal_flipped": flipped,
        "per_seed_signal_flips": per_seed_flip, "separable": bool(separable), "grade": g,
    })
    return res


def main() -> None:
    out = {L: grade_lesson(L, sp) for L, sp in SPEC.items()}
    rec = {"campaign_id": CAMPAIGN, "stage": "S3", "lessons": out,
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(os.path.join(OUT_DIR, "s3_summary.json"), "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=float)
    print(f"{'lesson':10s} {'m':>7s} {'n':>3s} {'K1':>3s} {'det':>9s} {'Δmed':>9s} {'IQR':>19s} "
          f"{'same':>5s} {'σ_old':>8s} {'sig o/f':>8s} grade")
    for L, r in out.items():
        if "delta_median" not in r:
            print(f"{L:10s} {r['m']:7.4g} {'':>3s} {r['grade']}")
            continue
        det = r["determinism_max_abs_diff_s0_s1"]
        print(f"{L:10s} {r['m']:7.4g} {len(r['delta_s']):3d} {'✓':>3s} {det if det is None else f'{det:.2e}':>9} "
              f"{r['delta_median']:+9.4f} [{r['delta_q1']:+8.4f},{r['delta_q3']:+8.4f}] {r['same_sign']:5d} "
              f"{r['sigma_seed_old'] if r['sigma_seed_old'] is not None else float('nan'):8.4f} "
              f"{str(r['signal_holds_old'])[0]}/{str(r['signal_holds_full'])[0]:>6s} {r['grade']}"
              f"{'  (σ_seed ≥ m: 原讀數單種子不可讀)' if r['single_seed_unreadable'] else ''}")


if __name__ == "__main__":
    main()
