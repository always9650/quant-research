"""TWD-DAT-005 S2 (T1), group g4: L-TSM13 / L-TSM14 / L-TSM15 / L-TSM16 under the corrected pool.

All four readings come out of the FROZEN-face run of `tools/tw_strong_move/g4_frozen.py::main`
(tool dd2870c, result 71651d2), plus the DEV leg of L-TSM14 from `g1_rules.py::main`
(af43f6f, see `s2_g1rules.py`). This wrapper runs g4's `main()` verbatim with
`--span frozen --draws 200 --seed 0` once per aprime pool variant (old=(), full, and the
three singles from `s1_census.VARIANTS['aprime']`), with these names swapped in the g4
module only:

  * `g4.load_panels` -> the recipe's own `tools.tw_strong_move.common.load_panels()` cache
                        `Datas/tw_strong_move_panels.pkl`, sha-pinned (`input_pin` "frozen"),
                        loaded once; for the fix variants `ex` also carries `px_last` from the
                        sha-pinned exec frame `Datas/tw_xsec_exec.pkl` via `attach_px_last`
                        (registry recipe `inputs`). The old variant gets the bare `ex`;
  * `g4.pool_mask`   -> `functools.partial(common.pool_mask, fixes=F)`;
  * `g4.ann`         -> pass-through recorder (same return value), so the UNMASKED 0050 leg
                        (whole window + 4 sub-windows, g4:97-98) is compared bit-for-bit (K2).

`pd.DataFrame.to_csv` is wrapped in-process to keep the arms frame at full precision (the
TSV prints %.4f). Nothing under tools/ or modules/ is edited (K4). The wrapper's old pool is
asserted bit-equal to `pool_mask(p, ex, "aprime")`. rng = default_rng(0) is re-created by
`main()` each run (R8): the random-10 null shares one rng with the block bootstrap and the
other arms, so null-based quantities carry MC re-draw, not only pool displacement.

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_g4.py
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)
os.chdir(ROOT)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_strong_move.common as smc  # noqa: E402
import tools.tw_strong_move.g4_frozen as g4  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
from s1_census import CAMPAIGN, CDIR, OUT_DIR, SCRATCH, VARIANTS, sha256_file  # noqa: E402
from s2_g1rules import _patched, run_g1  # noqa: E402

CACHE = os.path.join(ROOT, "Datas", "tw_strong_move_panels.pkl")
EXEC = os.path.join(ROOT, "Datas", "tw_xsec_exec.pkl")
SCR = os.path.join(SCRATCH, "s2_g4")
VARS = {"old": (), **VARIANTS["aprime"]}
SINGLES = ("turnover_raw", "floor_raw_prev", "lock_same_track")


def code_hash() -> dict:
    w = {n: sha256_file(os.path.join(HERE, n)) for n in ("s2_g4.py", "s2_g1rules.py")}
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w['s2_g4.py']}:{w['s2_g1rules.py']}:{head}".encode()
                                        ).hexdigest(),
            "wrapper_sha256": w, "git_head": head}


def load():
    manifest = {"tw_strong_move_panels.pkl": verify_file(CACHE, "frozen"),
                "tw_xsec_exec.pkl": verify_file(EXEC, "frozen")}
    p, ex = smc.load_panels(cache=CACHE)
    exec_df = pd.read_pickle(EXEC)
    ex_px = common.attach_px_last(ex, p, source=exec_df)
    del exec_df
    return p, ex, ex_px, manifest


def run_g4(p, ex, fixes: tuple, tag: str) -> dict:
    captured, ann_calls = {}, []
    orig_to_csv, orig_ann = pd.DataFrame.to_csv, g4.ann

    def to_csv(self, *a, **k):
        captured["df"] = self.copy()
        return orig_to_csv(self, *a, **k)

    def ann_rec(x, H):
        r = orig_ann(x, H)
        ann_calls.append(r)
        return r

    out = os.path.join(SCR, f"g4_frozen_{tag}.tsv")
    argv = ["g4_frozen", "--span", "frozen", "--draws", "200", "--seed", "0", "--out", out]
    buf = io.StringIO()
    pm = common.pin_kw(common.pool_mask, fixes=tuple(fixes))
    with _patched(g4, load_panels=lambda **kw: (p, ex), pool_mask=pm, ann=ann_rec), \
            _patched(pd.DataFrame, to_csv=to_csv), _patched(sys, argv=argv), \
            contextlib.redirect_stdout(buf):
        g4.main()
    log = os.path.join(SCR, f"g4_frozen_{tag}.log")
    with open(log, "w") as fh:
        fh.write(buf.getvalue())
    df = captured["df"].set_index("arm")
    arms = {a: {k: (v.item() if hasattr(v, "item") else v) for k, v in df.loc[a].items()}
            for a in ("A", "B", "C")}
    return {"arms": arms, "b0050_all": ann_calls[0], "b0050_sub": ann_calls[1:5], "log": log}


def r1(x):
    return None if x is None else float(x)


def main() -> None:
    os.makedirs(SCR, exist_ok=True)
    t0 = time.time()
    p, ex, ex_px, manifest = load()
    print(f"inputs {p.raw_close.shape} {time.time() - t0:.0f}s", flush=True)
    ok_orig = common.pool_mask(p, ex, "aprime", fixes=common.LEGACY_POOL)
    assert common.pool_mask(p, ex_px, "aprime", fixes=()).equals(ok_orig), "old pool != original"
    assert g4.pool_mask is common.pool_mask, "g4.pool_mask is not tools.tw_xsec.common.pool_mask"

    G4, G1, T = {}, {}, {}
    for v, fx in VARS.items():
        ts = time.time()
        exv = ex if v == "old" else ex_px
        G4[v] = run_g4(p, exv, fx, v)
        G1[v] = run_g1(p, exv, fx, CACHE, os.path.join(SCR, f"g1_rules_main_{v}.tsv"),
                       os.path.join(SCR, f"g1_rules_main_{v}.log"))
        T[v] = time.time() - ts
        A, C = G4[v]["arms"]["A"], G4[v]["arms"]["C"]
        print(f"{v:16s} A net {A['net']:+.4f} rel {A['rel']:+.4f} maxdd A {A['maxdd']:.4f} "
              f"C {C['maxdd']:.4f} | g1 f3 {G1[v]['f3_net']:+.4f} roll95 {G1[v]['f3_roll95']:+.4f} "
              f"gt_roll {G1[v]['folds_gt_roll']} | {T[v]:.0f}s", flush=True)
    with open(os.path.join(SCR, "raw.json"), "w") as fh:
        json.dump({"g4": G4, "g1": G1, "secs": T}, fh, indent=1, default=str)

    # K2: the UNMASKED 0050 leg must be bit-identical between old and every variant
    k2 = {"criterion": "0050 leg (whole frozen window + 4 sub-windows, g4:97-98) bit-identical "
                       "old vs full (design §7.5 K2)",
          "old": {"all": G4["old"]["b0050_all"], "sub": G4["old"]["b0050_sub"]}}
    for v in VARIANTS["aprime"]:
        same = (G4[v]["b0050_all"] == G4["old"]["b0050_all"]
                and G4[v]["b0050_sub"] == G4["old"]["b0050_sub"]
                and all(G4[v]["arms"][a]["b0050"] == G4["old"]["arms"][a]["b0050"] for a in "ABC"))
        k2[v] = {"identical": bool(same), "all": G4[v]["b0050_all"], "sub": G4[v]["b0050_sub"]}
    k2["pass"] = k2["full"]["identical"]
    if not k2["pass"]:
        print("STOP: K2 failed -- 0050 leg moved under the full pool", flush=True)
        with open(os.path.join(SCR, "k2_fail.json"), "w") as fh:
            json.dump(k2, fh, indent=1)
        sys.exit(2)

    base = {"campaign_id": CAMPAIGN, "stage": "S2", "tier": "T1", "pool_def": "aprime",
            "data_manifest_hash": manifest,
            "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
            "runtime_s": round(time.time() - t0, 1),
            "runtime_s_per_variant": {k: round(x, 1) for k, x in T.items()},
            "scratch_logs": {v: {"g4": G4[v]["log"], "g1": G1[v]["log"]} for v in VARS},
            **code_hash()}
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()

    def grade(d_full, m, flipped, signal_only=False):
        if flipped:
            return "翻"
        if signal_only:
            return "穩"
        if abs(d_full) >= m:
            return "翻"
        return "穩" if abs(d_full) < 0.25 * m else "動搖"

    def k1(old, pub, prec):
        tol = prec / 2
        diff = float(old - pub)
        return {"reproduced": bool(abs(diff) <= tol + 1e-12), "diff": diff, "tol": tol}

    def dump(lesson, rec):
        path = os.path.join(OUT_DIR, f"s2_{lesson}.json")
        with open(path, "w") as fh:
            json.dump({**base, "lesson": lesson, **rec, "generated_at": stamp}, fh, indent=1,
                      ensure_ascii=False, default=str)
        print("wrote", path, flush=True)

    rng_note = ("R8: g4_frozen main() re-seeds default_rng(0) each run; the random-10 null "
                "(null95, subs_gt_null) shares that rng with the arm-A block bootstrap and the "
                "other arms, whose draw counts depend on the pool -> null-based Δ includes MC "
                "re-draw, not only pool displacement.")

    # ---- L-TSM13: arm A rel to 0050 --------------------------------------------------------
    def tsm13_sig(v):
        A = G4[v]["arms"]["A"]
        r = {"A_net_gt_0": A["net"] > 0, "A_beats_null": bool(A["beats_null"]),
             "A_rel_gt_0": A["rel"] > 0,
             "A_frozen_over_A_dev": A["net"] / G1[v]["ss58_med"],
             "A_frozen_over_A_dev_gt_1": A["net"] / G1[v]["ss58_med"] > 1}
        r["holds"] = bool(r["A_net_gt_0"] and r["A_beats_null"] and r["A_rel_gt_0"]
                          and r["A_frozen_over_A_dev_gt_1"])
        return r

    rel = {v: G4[v]["arms"]["A"]["rel"] for v in VARS}
    s_old, s_full = tsm13_sig("old"), tsm13_sig("full")
    flipped = s_old["holds"] != s_full["holds"] or any(
        s_old[k] != s_full[k] for k in ("A_net_gt_0", "A_beats_null", "A_rel_gt_0",
                                       "A_frozen_over_A_dev_gt_1"))
    kk = k1(rel["old"], 65.4, 0.1)
    d = {v: rel[v] - rel["old"] for v in VARIANTS["aprime"]}
    aux_null = {v: G4[v]["arms"]["A"]["net"] - G4[v]["arms"]["A"]["null95"] for v in VARS}
    dump("L-TSM13", {
        "tier": "T1", "reading_def": "g4_frozen --span frozen arm A rel = A.net - b0050 (pp/yr; "
                                     "0050 UNMASKED); delta_def (A_new-0050_new)-(A_old-0050_old)",
        "published": 65.4, "published_tsv": 65.3891, "print_precision": 0.1,
        "old": rel["old"], "k1": kk,
        "variants": {v: rel[v] for v in VARIANTS["aprime"]},
        "delta": d, "m": 65.4, "m_unit": "pp/yr",
        "signal_def": "A.net>0 and A.net>A.null95 and A.rel>0; plus A_frozen/A_DEV>1 "
                      "(A_DEV = g1_rules main-cell mom20 four-fold median ss58_med, same pool)",
        "signal_old": s_old, "signal_full": s_full, "flipped": bool(flipped),
        "grade": grade(d["full"], 65.4, flipped) if kk["reproduced"] else "無法重現",
        "k2": k2,
        "aux": {"A_net": {v: G4[v]["arms"]["A"]["net"] for v in VARS},
                "A_null95": {v: G4[v]["arms"]["A"]["null95"] for v in VARS},
                "A_net_minus_null95": aux_null,
                "delta_A_minus_null95_full": aux_null["full"] - aux_null["old"],
                "A_dev_ss58_med": {v: G1[v]["ss58_med"] for v in VARS}},
        "notes": rng_note + " The reading itself (A.net, b0050) is deterministic; only the "
                 "A_beats_null leg of the signal is MC-dependent.",
    })

    # ---- L-TSM14: DEV f3 margin vs roll95 (+ FROZEN leg) ---------------------------------------
    mg = {v: G1[v]["f3_margin"] for v in VARS}
    sig14 = {v: {"dev_folds_gt_roll": G1[v]["folds_gt_roll"],
                 "dev_all_four": G1[v]["folds_gt_roll"] == 4,
                 "frozen_beats_roll": bool(G4[v]["arms"]["A"]["beats_roll"])} for v in VARS}
    for v in VARS:
        sig14[v]["holds"] = bool(sig14[v]["dev_all_four"] and not sig14[v]["frozen_beats_roll"])
    fl14 = sig14["full"]["holds"] != sig14["old"]["holds"] or (
        sig14["full"]["dev_all_four"] != sig14["old"]["dev_all_four"]
        or sig14["full"]["frozen_beats_roll"] != sig14["old"]["frozen_beats_roll"])
    k_net, k_roll = k1(G1["old"]["f3_net"], 30.4, 0.1), k1(G1["old"]["f3_roll95"], 26.8, 0.1)
    k14 = {"reproduced": bool(k_net["reproduced"] and k_roll["reproduced"]),
           "diff": {"f3_net": k_net["diff"], "f3_roll95": k_roll["diff"],
                    "f3_margin_vs_3.6": mg["old"] - 3.6},
           "tol": 0.05,
           "all_folds_vs_log": {"folds_old": G1["old"]["folds"], "folds_pub": [-5.9, 43.5, 30.4, 38.4],
                                "roll95_old": G1["old"]["roll95"],
                                "roll95_pub": [-20.8, 33.7, 26.8, 1.6]}}
    d14 = {v: mg[v] - mg["old"] for v in VARIANTS["aprime"]}
    fz = {v: G4[v]["arms"]["A"]["roll95"] - G4[v]["arms"]["A"]["net"] for v in VARS}
    dump("L-TSM14", {
        "tier": "T1", "reading_def": "DEV leg: g1_rules main cell mom20 k=10 H=20 sticky+slip 58.5, "
                                     "fold f3 net - fold-3 circular-roll p95 (pp/yr); delta_def "
                                     "(A_f3_new-roll95_f3_new)-(A_f3_old-roll95_f3_old)",
        "published": {"f3_net": 30.4, "f3_roll95": 26.8, "margin": 3.6}, "print_precision": 0.1,
        "old": mg["old"], "old_parts": {"f3_net": G1["old"]["f3_net"],
                                        "f3_roll95": G1["old"]["f3_roll95"]},
        "k1": k14,
        "variants": {v: mg[v] for v in VARIANTS["aprime"]},
        "variant_parts": {v: {"folds": G1[v]["folds"], "roll95": G1[v]["roll95"],
                              "margin": G1[v]["margin"]} for v in VARS},
        "delta": d14, "m": 3.6, "m_unit": "pp/yr",
        "signal_def": "DEV four folds all ss58_f_i > roll95_f_i (folds_gt_roll==4) and FROZEN "
                      "A.net < A.roll95 (beats_roll False); any change under full = flip",
        "signal_old": sig14["old"], "signal_full": sig14["full"], "flipped": bool(fl14),
        "grade": grade(d14["full"], 3.6, fl14) if k14["reproduced"] else "無法重現",
        "k2": None,
        "frozen_leg": {"def": "g4 frozen arm A: roll95 - A.net (pp/yr); aux m 198.7, delta_def "
                              "(roll95_new-A_new)-(roll95_old-A_old)",
                       "published": {"A_net": 117.2, "roll95": 315.9, "margin": 198.7},
                       "old": fz["old"], "k1": k1(fz["old"], 198.7, 0.1),
                       "variants": {v: fz[v] for v in VARIANTS["aprime"]},
                       "delta": {v: fz[v] - fz["old"] for v in VARIANTS["aprime"]},
                       "m": 198.7, "m_unit": "pp/yr",
                       "grade_aux_only": grade(fz["full"] - fz["old"], 198.7, False)},
        "notes": "DEV leg = g1_rules.main run on the main cell only (HS=(20,), KS=(10,) patched in "
                 "the g1 module): fold nets and the circular-roll null are deterministic (no rng), "
                 "so the off-cell grid cannot move them; roll95 per fold read at full precision via "
                 "a numpy pass-through proxy. The FROZEN leg (registry aux, m 198.7) is reported, "
                 "graded only as aux; FROZEN roll null is deterministic. R8: no random null enters "
                 "this reading or its signal; the g1 null95 (rng) is not used.",
    })

    # ---- L-TSM15 / L-TSM16: |C maxDD| - |A maxDD|/2 -----------------------------------------
    x = {v: abs(G4[v]["arms"]["C"]["maxdd"]) - abs(G4[v]["arms"]["A"]["maxdd"]) / 2 for v in VARS}

    def pfz(v):
        A, B, C = (G4[v]["arms"][a] for a in "ABC")
        return {"p1": bool(A["net"] > 0 and A["beats_null"]), "p2": bool(10.0 <= A["net"] <= 40.0),
                "p3": bool(np.sign(A["net"]) == np.sign(B["net"]) and abs(B["net"] - A["net"]) < 25),
                "p4": bool(C["net"] < A["net"] and abs(C["maxdd"]) < abs(A["maxdd"]) / 2),
                "C_uw_gt_A_uw": bool(C["underwater"] > A["underwater"]),
                "C_subs_gt_null_le_1": bool(C["subs_gt_null"] <= 1),
                "C_net_lt_A_net": bool(C["net"] < A["net"])}

    P = {v: pfz(v) for v in VARS}
    kA = k1(G4["old"]["arms"]["A"]["maxdd"], -42.1, 0.1)
    kC = k1(G4["old"]["arms"]["C"]["maxdd"], -22.3, 0.1)
    k15 = {"reproduced": bool(kA["reproduced"] and kC["reproduced"]),
           "diff": {"A_maxdd": kA["diff"], "C_maxdd": kC["diff"],
                    "A_maxdd_vs_tsv": G4["old"]["arms"]["A"]["maxdd"] - (-42.0672),
                    "C_maxdd_vs_tsv": G4["old"]["arms"]["C"]["maxdd"] - (-22.3425),
                    "reading_vs_1.25": x["old"] - 1.25},
           "tol": 0.05}
    d15 = {v: x[v] - x["old"] for v in VARIANTS["aprime"]}
    parts = {v: {"A_maxdd": G4[v]["arms"]["A"]["maxdd"], "C_maxdd": G4[v]["arms"]["C"]["maxdd"],
                 "A_net": G4[v]["arms"]["A"]["net"], "B_net": G4[v]["arms"]["B"]["net"],
                 "C_net": G4[v]["arms"]["C"]["net"],
                 "A_underwater": G4[v]["arms"]["A"]["underwater"],
                 "C_underwater": G4[v]["arms"]["C"]["underwater"],
                 "C_subs_gt_null": G4[v]["arms"]["C"]["subs_gt_null"],
                 "C_null95_sub_med": G4[v]["arms"]["C"]["null95_sub_med"],
                 "C_s1_s4": [G4[v]["arms"]["C"][f"s{i}"] for i in range(1, 5)]} for v in VARS}
    common_rec = {
        "tier": "T1",
        "reading_def": "g4_frozen --span frozen: |C.maxdd| - |A.maxdd|/2 (maxDD pp); P-FZ-04 "
                       "second half; delta_def (|C|_new-|A|_new/2)-(|C|_old-|A|_old/2)",
        "published": {"C_maxdd": -22.3, "A_maxdd": -42.1, "A_half": -21.05, "reading": 1.25},
        "print_precision": 0.1, "old": x["old"], "k1": k15,
        "variants": {v: x[v] for v in VARIANTS["aprime"]}, "variant_parts": parts,
        "delta": d15, "m": 1.25, "m_unit": "pp (maxDD 百分點)", "k2": None,
    }
    fl15 = any(P["full"][k] != P["old"][k] for k in ("p4", "C_uw_gt_A_uw", "C_subs_gt_null_le_1"))
    dump("L-TSM15", {
        **common_rec,
        "signal_def": "P-FZ-04 = (C.net<A.net) and (|C.maxdd|<|A.maxdd|/2) stays False under "
                      "full; plus C.underwater>A.underwater and C.subs_gt_null<=1; any change = flip",
        "signal_old": P["old"], "signal_full": P["full"], "flipped": bool(fl15),
        "grade": grade(d15["full"], 1.25, fl15) if k15["reproduced"] else "無法重現",
        "aux": {"C_minus_A_net": {v: parts[v]["C_net"] - parts[v]["A_net"] for v in VARS},
                "uwC_minus_uwA": {v: parts[v]["C_underwater"] - parts[v]["A_underwater"]
                                  for v in VARS}},
        "notes": "Shares one g4 run with L-TSM16 (same reading). maxDD of A and C is "
                 "deterministic (book/dd_stats, no rng). " + rng_note +
                 " Affects only the C.subs_gt_null<=1 side condition.",
    })
    fl16 = any(P["full"][k] != P["old"][k] for k in ("p1", "p2", "p3", "p4"))
    dump("L-TSM16", {
        **common_rec,
        "signal_def": "g4_frozen.py:210-218 p1==True and p2==p3==p4==False under full; any "
                      "change = flip",
        "signal_old": {k: P["old"][k] for k in ("p1", "p2", "p3", "p4")},
        "signal_full": {k: P["full"][k] for k in ("p1", "p2", "p3", "p4")},
        "flipped": bool(fl16),
        "grade": grade(d15["full"], 1.25, fl16) if k15["reproduced"] else "無法重現",
        "aux": {"p1_A_minus_null95": {v: parts[v]["A_net"] - G4[v]["arms"]["A"]["null95"]
                                      for v in VARS},
                "p2_A_minus_40": {v: parts[v]["A_net"] - 40.0 for v in VARS},
                "p3_absBA_minus_25": {v: abs(parts[v]["B_net"] - parts[v]["A_net"]) - 25
                                      for v in VARS}},
        "notes": "Same reading and same g4 run as L-TSM15 (computed once). " + rng_note +
                 " Affects only p1 (A.beats_null).",
    })
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
