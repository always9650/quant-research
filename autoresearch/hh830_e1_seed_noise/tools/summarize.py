"""HH-830 (TWD-DAT-004): recompute every reading from T0 and judge P1-P5 / D1-D3 / K1-K2.

Pure read of `t0/{a,b}_*.json` (no model runs). Definitions follow `../design.md` §5 and §7
verbatim: M = rank-arm hold f=0 k=5 inner-val 4-fold median (T0 `value`), sigma uses ddof=1,
percentiles use `numpy.percentile` default (linear), per-seed fold Q1 = T0 `value_q1`.

    uv run python autoresearch/hh830_e1_seed_noise/tools/summarize.py
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = os.path.join(HERE, "..", "t0")
OUT = os.path.join(T0, "summary.json")
POOLS = ("old", "full", "lock")
SEEDS = range(20)
# design.md §5 thresholds (frozen; do not edit)
P1_BAND = (6.0, 15.0)
P2_BAND = (30.0, 46.0)
P2_REF = 49.6
P3_SEP_MED, P3_SEP_SIGN = 5.0, 15
P4_BAND = (-8.0, 4.0)
D1_MED, D1_P10, D1_Q1 = 18.1, -8.5, 0.0
K1_VALUE, K1_TOL = 49.56846104716336, 0.01
K2_SIGMA = 25.0


def load(name: str) -> dict:
    with open(os.path.join(T0, name)) as f:
        return json.load(f)


def pct(x, q) -> float:
    return float(np.percentile(np.asarray(x, float), q))


def dist(x) -> dict:
    x = np.asarray(x, float)
    return {"n": int(x.size), "median": float(np.median(x)), "mean": float(x.mean()),
            "sd_ddof1": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max()),
            "p10": pct(x, 10), "p25": pct(x, 25), "p75": pct(x, 75), "p90": pct(x, 90)}


def paired(a, b) -> dict:
    d = np.asarray(b, float) - np.asarray(a, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    same = max(pos, neg)
    med = float(np.median(d))
    return {"delta": [round(float(v), 4) for v in d], **dist(d), "n_pos": pos, "n_neg": neg,
            "same_sign": same, "separable": bool(same >= P3_SEP_SIGN and abs(med) >= P3_SEP_MED)}


def main() -> None:
    a = {p: [load(f"a_{p}_s{s:02d}.json") for s in SEEDS] for p in POOLS}
    b = {p: load(f"b_{p}_s00.json") for p in POOLS}
    det = load("b_determinism.json")
    for p in POOLS:
        assert [r["seed"] for r in a[p]] == list(SEEDS) and all(r["pool"] == p for r in a[p])
    code_hashes = sorted({r["code_hash"] for p in POOLS for r in a[p]} | {b[p]["code_hash"] for p in POOLS})

    M = {p: [r["value"] for r in a[p]] for p in POOLS}
    out: dict = {"campaign_id": "TWD-DAT-004", "metric": a["old"][0]["metric"],
                 "platform_version": a["old"][0]["platform_version"],
                 "data_manifest_hash": a["old"][0]["data_manifest_hash"],
                 "t0_code_hashes": code_hashes, "n_trials": 3 * len(SEEDS) + len(POOLS),
                 "pools": {}}
    for p in POOLS:
        rk = [r["rank"] for r in a[p]]
        bs = [r["base_check"] for r in a[p]]
        folds = np.array([x["per_fold"] for x in rk], float)          # (seed, fold)
        out["pools"][p] = {
            "M": [round(v, 4) for v in M[p]],
            "M_dist": dist(M[p]),
            "fold_q1_dist": dist([r["value_q1"] for r in a[p]]),
            "per_fold": [{"iv_dates": rk[0]["iv_dates"][i], **dist(folds[:, i])} for i in range(folds.shape[1])],
            "n_iter_rank": dist(np.concatenate([x["n_iter"] for x in rk])),
            "n_iter_rank_per_fold": [dist([x["n_iter"][i] for x in rk]) for i in range(folds.shape[1])],
            "base_M_dist": dist([x["median"] for x in bs]),
            "base_n_iter": dist(np.concatenate([x["n_iter"] for x in bs])),
            "B_M": b[p]["value"], "B_per_fold": b[p]["rank"]["per_fold"],
        }
        if p != "old":
            pc = a[p][0]["pool_change"]
            out["pools"][p]["pool_change_vs_old"] = {
                seg: {k: pc[seg][k]["ratio"] for k in ("aprime_pool_mask", "N100_members")}
                for seg in ("inner_train", "inner_val")}
    out["paired_vs_old"] = {p: paired(M["old"], M[p]) for p in ("full", "lock")}
    out["paired_base_vs_old"] = {p: paired([r["base_check"]["median"] for r in a["old"]],
                                           [r["base_check"]["median"] for r in a[p]]) for p in ("full", "lock")}
    dB_full = b["full"]["value"] - b["old"]["value"]
    dB_lock = b["lock"]["value"] - b["old"]["value"]
    out["B"] = {"deterministic": det["deterministic"], "max_abs_diff": det["max_abs_diff"],
                "M": {p: b[p]["value"] for p in POOLS}, "delta_full": dB_full, "delta_lock": dB_lock}

    # ---- kill conditions
    k1 = a["old"][0]["k1"]
    sig_old = out["pools"]["old"]["M_dist"]["sd_ddof1"]
    k1_pass = bool(k1["pass"] and abs(M["old"][0] - K1_VALUE) <= K1_TOL)
    out["kill"] = {"K1": {"pass": k1_pass, **k1, "M_old_s00": M["old"][0]},
                   "K2": {"triggered": bool(sig_old > K2_SIGMA), "sigma_old": sig_old, "limit": K2_SIGMA}}

    # ---- frozen predictions
    med_old = out["pools"]["old"]["M_dist"]["median"]
    full = out["pools"]["full"]
    pf, pl = out["paired_vs_old"]["full"], out["paired_vs_old"]["lock"]
    d1 = {"a": {"value": full["M_dist"]["median"], "threshold": D1_MED, "pass": full["M_dist"]["median"] >= D1_MED},
          "b": {"value": full["M_dist"]["p10"], "threshold": D1_P10, "pass": full["M_dist"]["p10"] > D1_P10},
          "c": {"value": full["fold_q1_dist"]["median"], "threshold": D1_Q1, "pass": full["fold_q1_dist"]["median"] > D1_Q1}}
    d1_pass = all(v["pass"] for v in d1.values()) and not out["kill"]["K2"]["triggered"]
    p4_det = bool(det["deterministic"] and det["max_abs_diff"] == 0)
    p4_band = bool(P4_BAND[0] <= dB_full <= P4_BAND[1])
    out["predictions"] = {
        "P1": {"value": sig_old, "band": P1_BAND, "hit": bool(P1_BAND[0] <= sig_old <= P1_BAND[1])},
        "P2": {"value": med_old, "band": P2_BAND, "hit": bool(P2_BAND[0] <= med_old <= P2_BAND[1]),
               "falsifier_ge_49_6": bool(med_old >= P2_REF)},
        "P3": {"full_separable": pf["separable"], "lock_separable": pl["separable"],
               "hit": bool(not pf["separable"] and not pl["separable"])},
        "P4": {"deterministic": p4_det, "delta_B_full": dB_full, "band": P4_BAND, "band_hit": p4_band,
               "hit": bool(p4_det and p4_band)},
        "P5": {"hit": d1_pass},
    }
    out["decisions"] = {
        "D1": {**d1, "keep_in_register": d1_pass},
        "D2": {"anchor": full["M_dist"]["median"], "iqr": [full["M_dist"]["p25"], full["M_dist"]["p75"]]},
        "D3": {"delta_B_full": dB_full, "A_delta_full_p10_p90": [pf["p10"], pf["p90"]],
               "noise_scale": bool(pf["p10"] <= dB_full <= pf["p90"])},
    }
    h = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    out["summarize_code_hash"] = h
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")

    # ---- console table (the T1/T2 numbers)
    print(f"{'pool':5} {'med':>7} {'sd':>5} {'P10':>7} {'P25':>7} {'P75':>7} {'P90':>7} {'Q1med':>7} {'base':>7} {'B':>7}")
    for p in POOLS:
        m, q, bm = out["pools"][p]["M_dist"], out["pools"][p]["fold_q1_dist"], out["pools"][p]["base_M_dist"]
        print(f"{p:5} {m['median']:+7.2f} {m['sd_ddof1']:5.2f} {m['p10']:+7.2f} {m['p25']:+7.2f} {m['p75']:+7.2f} "
              f"{m['p90']:+7.2f} {q['median']:+7.2f} {bm['median']:+7.2f} {out['pools'][p]['B_M']:+7.2f}")
    for p in ("full", "lock"):
        d = out["paired_vs_old"][p]
        print(f"delta {p}: med {d['median']:+.2f} +{d['n_pos']}/-{d['n_neg']} P10 {d['p10']:+.2f} P90 {d['p90']:+.2f} sep={d['separable']}")
    print("fold medians:", {p: [round(f["median"], 2) for f in out["pools"][p]["per_fold"]] for p in POOLS})
    print("predictions:", {k: v["hit"] for k, v in out["predictions"].items()},
          "D1 keep:", d1_pass, "D3 noise:", out["decisions"]["D3"]["noise_scale"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
