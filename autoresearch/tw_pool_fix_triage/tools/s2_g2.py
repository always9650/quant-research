"""TWD-DAT-005 S2 (T1), group g2: L-TSM04 (mom20 leg), L-TSM05, L-TSM07, L-TSM08.

Every reading is recomputed on its ORIGINAL code path with only the pool swapped.
The pool is passed in as an `ok` mask built here via `common.pool_mask(p, ex,
"aprime", fixes=F)`, F from `s1_census.VARIANTS['aprime']` (old=(), full, and the
three singles). Nothing under tools/ or modules/ is edited (K4). Inputs are the
pinned (p, ex) of `s1_census.load_inputs` (tw_daily end=2026-09-04 + content sha,
exec pkl sha-verified, px_last from the exec frame), `ex` cut to the
tw_strong_move EXEC_KEYS (+ px_last, read only by the fixes).

  tsm04   L-TSM04 mom20 leg: `g2_tail_clf.py` carrier arm (registry recipe: Slice
          :164-176 + econ :179-186, the main() set-up :241-262), NOT g2_5 (`narrow()`
          moves the slip fillna median, registry aux). No LightGBM fit. All 5 pools
          in one process (cheap).
  gate    L-TSM05/07/08: `g2_5_market_gate.py:main()` (--direction below, --seed 0,
          --draws 200), one process per pool (`--variant`). The loop below is
          main()'s carrier / cell loop line for line, calling the module's own
          functions (gate_vars, narrow, econ_gated, book, Slice, dd_stats,
          summarize), with ONE runtime cut that leaves every reading bit-identical:
            * random-f draws d >= DD_DRAWS (50..199) still consume
              `rng.random(len(Sx.sl))` exactly as main() does, but their
              `econ_gated` (rng-free: boot=False) is not evaluated -- it only
              feeds rnd95 / rnd_med_of_med95 -> gate_pass, none of which is a
              g2 reading;
            * the circular-roll null (rng-free, feeds roll95 / gate_pass only)
              is skipped.
          rng is consumed only by block_boot (base, boot=True) and rng.random
          (draws), so the stream -- and rnd_maxdd_med / p05 of the first 50
          draws -- is unchanged. The old run is checked column by column against
          the published `g2_5_market_gate.tsv` (4 dp). Original 2730 s/run.
  report  assemble t0/s2_L-TSM05.json, s2_L-TSM07.json, s2_L-TSM08.json from the
          five gate TSVs.

    uv run python autoresearch/tw_pool_fix_triage/tools/s2_g2.py tsm04
    uv run python autoresearch/tw_pool_fix_triage/tools/s2_g2.py gate --variant old
    uv run python autoresearch/tw_pool_fix_triage/tools/s2_g2.py report
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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

import tools.tw_xsec.common as common  # noqa: E402
from s1_census import (CAMPAIGN, OUT_DIR, SCRATCH, VARIANTS, load_inputs,  # noqa: E402
                       sha256_file)

WORK = os.path.join(SCRATCH, "s2_g2")
REPORTS = os.path.join(ROOT, "autoresearch", "tw_stock_strong_move", "reports")
PUB_GATE_TSV = os.path.join(REPORTS, "g2_5_market_gate.tsv")
PUB_TAIL_TSV = os.path.join(REPORTS, "g2_tail_clf.tsv")
POOL_VARIANTS = {"old": (), **VARIANTS["aprime"]}
SCRIPTS = {"g2_tail_clf": "tools/tw_strong_move/g2_tail_clf.py",
           "g2_5_market_gate": "tools/tw_strong_move/g2_5_market_gate.py",
           "g1_rules": "tools/tw_strong_move/g1_rules.py",
           "tw_strong_move_common": "tools/tw_strong_move/common.py",
           "tw_xsec_common": "tools/tw_xsec/common.py",
           "s1_k1_feasibility": "autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py"}


# ── shared plumbing (also imported by s2_bsz.py) ─────────────────────────────
def code_hash(wrapper: str) -> dict:
    w = sha256_file(os.path.abspath(wrapper))
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head,
            "script_sha256": {k: sha256_file(os.path.join(ROOT, v)) for k, v in SCRIPTS.items()}}


def inputs() -> tuple:
    """Pinned (p, ex, manifest); ex cut to tw_strong_move EXEC_KEYS + px_last."""
    from tools.tw_strong_move.common import EXEC_KEYS
    p, ex, manifest = load_inputs()
    ex = {k: ex[k] for k in (*EXEC_KEYS, "px_last")}
    return p, ex, manifest


def pools(p, ex, names=tuple(POOL_VARIANTS)) -> dict:
    """{variant: aprime mask}; old asserted bit-equal to the scripts' own pool line."""
    out = {v: common.pool_mask(p, ex, "aprime", fixes=POOL_VARIANTS[v]) for v in names}
    if "old" in out:
        from tools.tw_strong_move import g2_5_market_gate as g25, g2_tail_clf as g2t
        ex_pub = {k: v for k, v in ex.items() if k != "px_last"}   # what the scripts see
        ref = g25.pool_mask(p, ex_pub, "aprime", fixes=common.LEGACY_POOL)
        assert out["old"].equals(ref), "old pool != g2_5 pool_mask(p, ex, 'aprime')"
        assert g2t.pool_mask is g25.pool_mask is common.pool_mask
    return out


def grade(delta: float, m: float, flipped: bool) -> str:
    if flipped or abs(delta) >= m:
        return "翻"
    return "穩" if abs(delta) < 0.25 * m else "動搖"


def k1(old: float, published: float, prec: float) -> dict:
    tol = prec / 2
    diff = old - published
    return {"reproduced": bool(abs(diff) <= tol + 1e-12), "diff": diff, "tol": tol}


def write_json(lesson_file: str, rec: dict, wrapper: str, manifest: dict, t0: float) -> str:
    rec = {"campaign_id": CAMPAIGN, "stage": "S2", **rec, **code_hash(wrapper),
           "data_manifest_hash": manifest,
           "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip(),
           "runtime_s": round(time.time() - t0, 1),
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    path = os.path.join(OUT_DIR, lesson_file)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
    return path


# ── L-TSM04 mom20 leg: g2_tail_clf carrier arm ──────────────────────────────
def tsm04() -> None:
    from tools.tw_strong_move import g2_tail_clf as g2t
    from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, signals
    from tools.tw_xsec.folds import dev_index, folds
    from tools.tw_xsec.g1_baselines import flags
    t0 = time.time()
    p, ex, manifest = inputs()
    P = pools(p, ex)
    H, k = g2t.MAIN_H, g2t.MAIN_K
    # g2_tail_clf.main() :245-262, pool-independent part
    unbuy = flags(p, ex)["unbuyable"]
    idx = p.adj_close.index
    dev = dev_index(idx)
    F = folds(len(dev), g2t.PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    carrier_sig = signals(p, ex, same_track=False)[g2t.CARRIER]
    res = {}
    for v, ok in P.items():
        day_ok = ok.sum(axis=1).ge(MIN_NAMES)
        iv_days = [dev[f.inner_val] for f in F]
        SL = [g2t.Slice(p, ex, ok, unbuy, R, day_ok,
                        d[day_ok.reindex(d).fillna(False).to_numpy()], H) for d in iv_days]
        rng = np.random.default_rng(0)        # value is rng-free (boot only drives the CI)
        nets = [g2t.econ(carrier_sig, S, k, H, rng, boot=False)[0] for S in SL]
        res[v] = {"folds": [float(x) for x in nets], "med": g2t.summarize(np.array(nets))["med"],
                  "iv_days": [len(S.days) for S in SL]}
        print(f"{v:16s} folds {np.round(nets, 4)} med {res[v]['med']:+.4f}", flush=True)
    pub = pd.read_csv(PUB_TAIL_TSV, sep="\t")
    pub_folds = pub[pub.arm == "carrier_mom20"].sort_values("fold").net.to_numpy()
    published, B_pub, m = 15.3, 12.5, 2.8
    old = res["old"]["med"]
    kk = k1(old, published, 0.1)
    d = {v: res[v]["med"] - old for v in POOL_VARIANTS if v != "old"}
    sig_old = old > B_pub
    sig_full = res["full"]["med"] > B_pub          # B held at published (provisional)
    flipped = sig_old != sig_full
    rec = {
        "lesson": "L-TSM04", "leg": "mom20", "tier": "T1", "pool_def": "aprime",
        "reading_def": "mom20 top-10 carrier, inner-val 4-fold median net %/yr "
                       "(g2_tail_clf carrier arm, 58.5 bps + sticky + slippage)",
        "published": published, "print_precision": 0.1,
        "old": old, "old_folds": res["old"]["folds"],
        "published_tsv_folds_4dp": [float(x) for x in pub_folds],
        "old_folds_match_tsv_4dp": bool(np.allclose(np.round(res["old"]["folds"], 4), pub_folds,
                                                    atol=1e-4, rtol=0)),
        "k1": kk,
        "variants": {v: res[v]["med"] for v in POOL_VARIANTS if v != "old"},
        "variant_folds": {v: res[v]["folds"] for v in POOL_VARIANTS},
        "inner_val_days": {v: res[v]["iv_days"] for v in POOL_VARIANTS},
        "delta_A": d,
        "delta": {"full": d["full"], **{f"{v}": d[v] for v in d if v != "full"}},
        "delta_def": "provisional: (A_new - B_pub) - (A_old - B_pub) = A_new - A_old; "
                     "final per registry = (A_new - B_new) - (A_old - B_old) with S3 seed-median dB",
        "m": m, "m_unit": "pp/yr（四折中位 net 差）",
        "signal_def": "mom20 四折中位 net > LightGBM 主臂四折中位 net；provisional: B = published +12.5",
        "B_held": B_pub,
        "signal_old": bool(sig_old), "signal_full": bool(sig_full), "flipped": bool(flipped),
        "grade": grade(d["full"], m, flipped) if kk["reproduced"] else "無法重現",
        "grade_provisional": True,
        "k2": None,
        "notes": "PROVISIONAL grade: LightGBM leg B held at its published +12.5 (dB = 0). "
                 "Final grade needs S3's seed-median dB: delta = (A_new - A_old) - median_s(B_new,s - B_old,s). "
                 "Carrier path = g2_tail_clf (not g2_5, whose narrow() shifts the slip fillna median). "
                 "Deterministic (econ value is rng-free; boot off). No 0050 leg in the reading -> k2 n/a.",
    }
    if not kk["reproduced"]:
        rec.update(delta=None, grade="無法重現")
    path = write_json("s2_L-TSM04_mom20.json", rec, __file__, manifest, t0)
    print(f"wrote {path}")


# ── L-TSM05/07/08: g2_5_market_gate main() per pool ─────────────────────────
def gate(variant: str, seed: int = 0, draws: int = 200) -> None:
    from tools.tw_strong_move import g2_5_market_gate as g25
    from tools.tw_strong_move.common import MIN_NAMES, fwd_ret, signals, top_k
    from tools.tw_xsec.folds import dev_index, folds
    from tools.tw_xsec.g1_baselines import flags
    os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    p, ex, manifest = inputs()
    ok = pools(p, ex, ("old",) if variant == "old" else (variant,))[variant]
    # ---- g2_5_market_gate.main() from `rng = ...` on; direction = "below" ----
    rng = np.random.default_rng(seed)
    k, H = g25.MAIN_K, g25.MAIN_H
    unbuy = flags(p, ex)["unbuyable"]
    dev = dev_index(p.adj_close.index)
    F = folds(len(dev), g25.PURGE)
    R = fwd_ret(ex["vwpc"], p.adj_close, H)
    day_ok = ok.sum(axis=1).ge(MIN_NAMES)
    Z = g25.gate_vars(p, ex, ok)
    sig = signals(p, ex, same_track=False)
    iv = [dev[f.inner_val] for f in F]
    SL = [g25.Slice(p, ex, ok, unbuy, R, day_ok, d[day_ok.reindex(d).fillna(False).to_numpy()], H)
          for d in iv]
    print(f"[{variant}] loaded {time.time()-t0:.0f}s | DEV {len(dev)} | inner-val "
          + " ".join(f"{len(S.days)}" for S in SL), flush=True)
    rows = []
    for carrier in g25.CARRIERS:
        M_full = top_k(sig[carrier], ok, k) & day_ok.to_numpy()[:, None]
        SLc = []
        for S in SL:
            c = M_full.loc[S.sl].any()
            c = c[c].index
            SLc.append((g25.narrow(S, c), M_full.loc[S.sl, c]))
        base_net, base_books, base_s = [], [], []
        for Sx, M in SLc:
            v, ci, s, Mg, cf = g25.econ_gated(M, Sx, None, H, rng, boot=True)
            base_net.append(v); base_s.append(s)
            base_books.append(g25.book(Mg, cf, Sx, k, H))
        b = g25.summarize(np.array(base_net))
        base_book = pd.concat(base_books).sort_index()
        bdd, buw, bann = g25.dd_stats(base_book)
        rows.append(dict(carrier=carrier, gate="none", tau=np.nan, f_trade=1.0,
                         med=b["med"], q1=b["q1"], med_ex4=b["med_ex4"],
                         **{f"f{i+1}": v for i, v in enumerate(base_net)},
                         maxdd=bdd, underwater=buw, book_ann=bann))
        sall = pd.concat(base_s).sort_index().dropna()
        for gname, z in Z.items():
            zz = z.reindex(sall.index)
            d = pd.DataFrame({"net": sall, "z": zz}).dropna()
            q = pd.qcut(d.z, 5, labels=False, duplicates="drop")
            g5 = d.groupby(q).net
            rows.append(dict(carrier=carrier, gate=f"diag_{gname}", tau=np.nan,
                             **{f"q{i+1}_bps": v * 1e4 for i, v in enumerate(g5.mean())},
                             spearman=float(d.z.corr(d.net, method="spearman"))))
        for gname, z in Z.items():
            for tau in g25.TAU_GRID[gname]:
                g = z >= tau
                nets, f_tr, books = [], [], []
                for Sx, M in SLc:
                    v, _, _, Mg, cf = g25.econ_gated(M, Sx, g, H, rng)
                    nets.append(v)
                    f_tr.append(float(g.reindex(Sx.days).fillna(False).mean()))
                    books.append(g25.book(Mg, cf, Sx, k, H))
                st = g25.summarize(np.array(nets))
                gdd, guw, gba = g25.dd_stats(pd.concat(books).sort_index())
                f = float(np.mean(f_tr))
                rdd = []
                for d_ in range(draws):
                    dd_books = []
                    for i, (Sx, M) in enumerate(SLc):
                        gr = pd.Series(rng.random(len(Sx.sl)) < f_tr[i], index=Sx.sl)
                        if d_ < g25.DD_DRAWS:         # d >= 50: rng consumed, econ not needed
                            v, _, _, Mg, cf = g25.econ_gated(M, Sx, gr, H, rng)
                            dd_books.append(g25.book(Mg, cf, Sx, k, H))
                    if d_ < g25.DD_DRAWS:
                        rdd.append(g25.dd_stats(pd.concat(dd_books).sort_index())[0])
                rnd_dd_med, rnd_dd_p05 = float(np.median(rdd)), float(np.percentile(rdd, 5))
                sdd, suw, sann = g25.dd_stats(base_book * f)        # roll null skipped
                rows.append(dict(
                    carrier=carrier, gate=gname, tau=tau, f_trade=f,
                    med=st["med"], q1=st["q1"], med_ex4=st["med_ex4"],
                    **{f"f{i+1}": v for i, v in enumerate(nets)},
                    maxdd=gdd, underwater=guw, book_ann=gba,
                    rnd_maxdd_med=rnd_dd_med, rnd_maxdd_p05=rnd_dd_p05,
                    scaled_maxdd=sdd, scaled_uw=suw, scaled_ann=sann,
                    folds_gt_base=int((np.array(nets) > np.array(base_net)).sum())))
                print(f"  [{variant}] {carrier} {gname:8s} tau {tau:+.2f} f {f:.2f} med {st['med']:+6.1f} "
                      f"(base {b['med']:+.1f}) maxDD {gdd:6.1f} rand-f {rnd_dd_med:.1f} scaled {sdd:.1f} "
                      f"| {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(WORK, f"gate_{variant}.tsv")
    df.to_csv(out, sep="\t", index=False, float_format="%.6f")
    ma60 = Z["ma60"]
    meta = {"variant": variant, "fixes": list(POOL_VARIANTS[variant]), "seed": seed, "draws": draws,
            "runtime_s": round(time.time() - t0, 1), "manifest": manifest,
            "ma60_sha256": hashlib.sha256(ma60.to_numpy().tobytes()
                                          + ma60.index.asi8.tobytes()).hexdigest(),
            "bench_0050_adj_sha256": hashlib.sha256(
                p.adj_close["0050"].to_numpy().tobytes()).hexdigest(),
            "f_trade_ma60": {f"{r['carrier']}:{r['tau']:+.2f}": r["f_trade"] for r in rows
                             if r["gate"] == "ma60"},
            "inner_val_days": [len(S.days) for S in SL],
            "pool_symdays_inner_val": int(sum(ok.loc[S.days].values.sum() for S in SL))}
    with open(os.path.join(WORK, f"gate_{variant}.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(f"wrote {out} in {time.time()-t0:.0f}s")
    if variant == "old":
        check_old_vs_published(df)


CHECK_COLS = ("f_trade", "med", "q1", "med_ex4", "f1", "f2", "f3", "f4", "maxdd", "underwater",
              "book_ann", "q1_bps", "q2_bps", "q3_bps", "q4_bps", "q5_bps", "spearman",
              "rnd_maxdd_med", "rnd_maxdd_p05", "scaled_maxdd", "scaled_uw", "scaled_ann",
              "folds_gt_base")


def _key(df):
    return df.assign(tau=df.tau.round(4).fillna(-9)).set_index(["carrier", "gate", "tau"])


def check_old_vs_published(df: pd.DataFrame) -> dict:
    pub = _key(pd.read_csv(PUB_GATE_TSV, sep="\t"))
    mine = _key(df).reindex(pub.index)
    res = {}
    for c in CHECK_COLS:
        if c not in pub.columns:
            continue
        a, b = mine[c].astype(float).round(4), pub[c].astype(float)
        if (a.isna() != b.isna()).any():
            res[c] = float("inf")                  # NaN pattern differs = mismatch
            continue
        diff = (a - b).abs().dropna()
        res[c] = float(diff.max()) if len(diff) else 0.0
    bad = {c: v for c, v in res.items() if not (v <= 1.5e-4)}
    print("old vs published g2_5_market_gate.tsv max|diff| (4dp): "
          + " ".join(f"{c}={v:.4g}" for c, v in res.items()))
    print("  ALL MATCH" if not bad else f"  MISMATCH {bad}")
    return {"max_abs_diff_4dp": res, "all_match": not bad}


# ── report: L-TSM05 / 07 / 08 ───────────────────────────────────────────────
def report() -> None:
    t0 = time.time()
    G, meta = {}, {}
    for v in POOL_VARIANTS:
        G[v] = _key(pd.read_csv(os.path.join(WORK, f"gate_{v}.tsv"), sep="\t"))
        meta[v] = json.load(open(os.path.join(WORK, f"gate_{v}.json")))
    chk = check_old_vs_published(G["old"].reset_index())
    manifest = meta["old"]["manifest"]
    cells = lambda df: df[df.index.get_level_values("gate").isin(["breadth", "ma60"])]  # noqa: E731
    base = lambda df, c: df.loc[(c, "none", -9.0)]  # noqa: E731
    k2 = {"definition": "0050 leg = ma60 gate series (0050 adj close / 60d mean - 1, UNMASKED); "
                        "must be bit-identical across pools",
          "ma60_sha256": {v: meta[v]["ma60_sha256"] for v in POOL_VARIANTS},
          "bench_0050_adj_sha256": {v: meta[v]["bench_0050_adj_sha256"] for v in POOL_VARIANTS}}
    k2["bit_identical_old_full"] = (k2["ma60_sha256"]["old"] == k2["ma60_sha256"]["full"]
                                    and k2["bench_0050_adj_sha256"]["old"]
                                    == k2["bench_0050_adj_sha256"]["full"])
    k2["bit_identical_all"] = (len(set(k2["ma60_sha256"].values())) == 1
                               and len(set(k2["bench_0050_adj_sha256"].values())) == 1)
    k2["f_trade_ma60_note"] = ("per-fold f of the ma60 cells is pool-dependent only through "
                               "day_ok (>= 20 names); identical old/full: "
                               + str(meta["old"]["f_trade_ma60"] == meta["full"]["f_trade_ma60"]))
    if not k2["bit_identical_old_full"]:
        print("STOP: K2 -- 0050 leg differs between old and full")
    r8 = ("R8: random-f null rerun with the original seed 0 / 200 draws, rng stream unchanged; "
          "the pool change moves the block_boot draw count (non-NaN days) and the per-draw "
          "books, so delta includes Monte-Carlo resampling of the 50-draw random-f maxDD median. ")
    cut = ("Runtime cut (bit-identical): draws 50..199 consume rng but skip econ (feed gate_pass "
           "only); roll null skipped (rng-free, gate_pass only). Old run matched the published "
           f"TSV on all checked columns at 4 dp: {chk['all_match']}.")
    common_rec = {"tier": "T1", "pool_def": "aprime", "print_precision": 0.1,
                  "k2": k2, "old_vs_published_tsv": chk}

    def finish(lesson, cell, published, reading_def, m, m_unit, signal_def, delta_def,
               val, sig, extra_notes, read_pair):
        old = val(G["old"])
        dv = {v: val(G[v]) for v in POOL_VARIANTS if v != "old"}
        delta = {v: dv[v] - old for v in dv}
        k1s = [k1(a, b_, 0.1) for a, b_ in zip(read_pair(G["old"]), published)]
        k1r = {"reproduced": all(x["reproduced"] for x in k1s),
               "diff": [x["diff"] for x in k1s], "tol": 0.05,
               "components": ["gate", "comparator"]}
        so, sf = sig(G["old"]), sig(G["full"])
        flipped = bool(so["holds"] and not sf["holds"])
        rec = {"lesson": lesson, **common_rec, "cell": cell, "reading_def": reading_def,
               "published": published, "old": old, "old_pair": read_pair(G["old"]),
               "k1": k1r, "variants": dv,
               "variant_pairs": {v: read_pair(G[v]) for v in POOL_VARIANTS},
               "delta": delta, "delta_def": delta_def, "m": m, "m_unit": m_unit,
               "signal_def": signal_def, "signal_old": so, "signal_full": sf,
               "signal_singles": {v: sig(G[v]) for v in POOL_VARIANTS if v not in ("old", "full")},
               "flipped": flipped,
               "grade": grade(delta["full"], m, flipped) if k1r["reproduced"] else "無法重現",
               "notes": r8 + cut + extra_notes}
        if not k1r["reproduced"]:
            rec["delta"] = None
        if not k2["bit_identical_old_full"]:
            rec["grade"] = "STOP(K2)"
        path = write_json(f"s2_{lesson}.json", rec, __file__, manifest, t0)
        print(f"{lesson}: old {old:+.4f} full {dv['full']:+.4f} d {delta['full']:+.4f} "
              f"flip {flipped} grade {rec['grade']} -> {path}")

    # L-TSM05: mom60 x ma60 tau=-0.10, gate maxDD - random-f maxDD median
    c05 = ("mom60", "ma60", -0.1)
    def sig05(df):
        c = cells(df)
        gap = c.maxdd - c.rnd_maxdd_med
        n_deeper = int((gap < 0).sum())
        return {"holds": n_deeper == len(c), "cells_deeper": n_deeper, "cells": len(c),
                "closest_cell": "/".join(map(str, gap.idxmax())), "closest_gap": float(gap.max())}
    finish("L-TSM05", c05, [-45.7, -45.4],
           "mom60 x ma60 tau=-0.10: gate day-book maxDD vs random-f (same f) maxDD median of 50 draws, %",
           0.3, "pp maxDD", "24/24 cells gate maxDD < random-f maxDD median; any cell >= flips",
           "(gateDD_new - rndDD_new) - (gateDD_old - rndDD_old), mom60 x ma60 tau=-0.10",
           lambda df: float(df.loc[c05, "maxdd"] - df.loc[c05, "rnd_maxdd_med"]), sig05,
           " Underwater-days clause (481 -> 633~696) is aux, not graded.",
           lambda df: [float(df.loc[c05, "maxdd"]), float(df.loc[c05, "rnd_maxdd_med"])])

    # L-TSM07: f=0.13 cell (ma60 tau=+0.05), mom60 gate maxDD - random-f median
    c07 = ("mom60", "ma60", 0.05)
    def sig07(df):
        out = {"holds": True}
        for car in ("mom20", "mom60"):
            r = df.loc[(car, "ma60", 0.05)]
            out[car] = {"maxdd": float(r.maxdd), "rnd_maxdd_med": float(r.rnd_maxdd_med),
                        "scaled_maxdd": float(r.scaled_maxdd), "f_trade": float(r.f_trade),
                        "deeper_than_rnd": bool(r.maxdd < r.rnd_maxdd_med),
                        "deeper_than_scaled": bool(r.maxdd < r.scaled_maxdd)}
            out["holds"] &= out[car]["deeper_than_rnd"] and out[car]["deeper_than_scaled"]
        return out
    finish("L-TSM07", c07, [-10.4, -7.3],
           "mom60 x ma60 tau=+0.05 (f~0.13): gate maxDD vs random-f maxDD median, %",
           3.1, "pp maxDD", "f=0.13 cell, both carriers: gate maxDD deeper than random-f median AND "
           "than scaled line; either fails -> flip",
           "(gateDD_new - rndDD_new) - (gateDD_old - rndDD_old), mom60 x ma60 tau=+0.05",
           lambda df: float(df.loc[c07, "maxdd"] - df.loc[c07, "rnd_maxdd_med"]), sig07,
           " 7.7x = 1/f identity is aux (pool enters only via f).",
           lambda df: [float(df.loc[c07, "maxdd"]), float(df.loc[c07, "rnd_maxdd_med"])])

    # L-TSM08: mom20 x ma60 tau=-0.10, gate 4-fold median - ungated base median
    c08 = ("mom20", "ma60", -0.1)
    def sig08(df):
        c = cells(df)
        bm = pd.Series([float(base(df, car).med) for car in c.index.get_level_values("carrier")],
                       index=c.index)
        gap = c.med - bm
        n = int((gap < 0).sum())
        return {"holds": n == len(c), "cells_below_base": n, "cells": len(c),
                "closest_cell": "/".join(map(str, gap.idxmax())), "closest_gap": float(gap.max())}
    finish("L-TSM08", c08, [12.7, 15.2],
           "mom20 x ma60 tau=-0.10: gate (capital-neutral) inner-val 4-fold median net vs ungated base, %/yr",
           2.5, "pp/yr", "24/24 cells gate 4-fold median < ungated base median; any cell >= flips",
           "(gate_med_new - base_med_new) - (gate_med_old - base_med_old), mom20 x ma60 tau=-0.10",
           lambda df: float(df.loc[c08, "med"] - base(df, "mom20").med), sig08,
           " Gate/base medians are rng-free (deterministic); only the R8 sentence about the shared "
           "stream applies to the run, not to this reading.",
           lambda df: [float(df.loc[c08, "med"]), float(base(df, "mom20").med)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("tsm04", "gate", "report"))
    ap.add_argument("--variant", choices=tuple(POOL_VARIANTS), default="old")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.cmd == "tsm04":
        tsm04()
    elif a.cmd == "gate":
        gate(a.variant)
    else:
        report()


if __name__ == "__main__":
    main()
