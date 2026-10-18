"""TWD-DAT-007 S1 (zero-parameter) -- L-TWX02 rank#1 net shift, decomposed by same-name / switch days.

Same reading path as TWD-DAT-005 `tw_pool_fix_triage/tools/s2_xsec.py::g1_reading` (design.md §7.1):
`g1_baselines.pool_mask` is rebound to `functools.partial(common.pool_mask, fixes=F)` with F written
out explicitly (old = (), full = POOL_FIXES literal), so the reading does not depend on the C-5 default.
Nothing under tools/ or modules/ is edited (K4).

    uv run python autoresearch/tw_twx02_rank1_shift/tools/s1_decomp.py
"""
from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CDIR = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(CDIR, "..", ".."))
PARENT_TOOLS = os.path.join(ROOT, "autoresearch", "tw_pool_fix_triage", "tools")
for _p in (ROOT, PARENT_TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tools.tw_xsec.common as common  # noqa: E402
import tools.tw_xsec.g1_baselines as g1  # noqa: E402
import s1_census as s1  # noqa: E402

CAMPAIGN = "TWD-DAT-007"
OUT_DIR = os.path.join(CDIR, "t0")
FIG_DIR = os.path.join(CDIR, "reports")
PARENT_T0 = os.path.join(ROOT, "autoresearch", "tw_pool_fix_triage", "t0", "s2_L-TWX02.json")
N_TOP = 100
COST = g1.PRIMARY_COST_BPS                       # 58.5
FULL = ("turnover_raw", "floor_raw_prev", "lock_same_track")
SINGLE = {f: (f,) for f in FULL}
ARMS = {"old": (), "full": FULL, "turnover_raw": ("turnover_raw",)}
PUBLISHED = {"as_quoted": -2.28, "buyable_only": -2.11}           # registry L-TWX02 / study_a_prime.md:53
K1_TOL = 0.01
SHA = {"tw_xsec_exec.pkl": "9b6f5b19a223280c8742614353257063018e746161ca368f84de6adde8803a5f",
       "tw_daily.bars": "a1248da703ad1854fe16eb26be890e20b38b38623b8ff90c391bddc501f21581"}
OFFSETS = [o for o in range(-50, 51, 5) if o]   # g1_baselines.py:431, 20 symmetric offsets


def provenance() -> dict:
    w = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return {"code_hash": hashlib.sha256(f"{w}:{head}".encode()).hexdigest(),
            "wrapper_sha256": w, "git_head": head,
            "platform_version": open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()}


def with_fixes(fixes):
    orig = g1.pool_mask
    g1.pool_mask = functools.partial(common.pool_mask, fixes=tuple(fixes))
    return orig


def arm(p, ex, fixes, unbuy) -> dict:
    orig = with_fixes(fixes)
    try:
        Y, rk = g1.universe(p, ex, g1.boards(p)["chg"], "V", N_TOP, pool_def="aprime")
    finally:
        g1.pool_mask = orig
    out = {"Y": Y, "rk": rk}
    rk_ok = rk.where(g1.sel(rk, None, N_TOP)).where(~unbuy)
    for tag, r in (("as_quoted", rk), ("buyable_only", rk_ok)):
        pick = g1.sel(r, 1, N_TOP)
        g = g1.basket(Y, pick)
        names = pick.loc[g.index]
        assert (names.sum(axis=1) == 1).all(), f"{tag}: rank#1 not unique on some day"
        out[tag] = {"g": g, "net": g - COST / 1e4, "name": names.idxmax(axis=1),
                    "stats": g1.stats(g, COST)}
    return out


def decompose(a, b, tag, single_rk=None) -> tuple[dict, pd.DataFrame]:
    """b relative to a (a = old)."""
    A, B = a[tag], b[tag]
    D = A["net"].index.intersection(B["net"].index)
    only = {"only_a": int(len(A["net"].index.difference(D))),
            "only_b": int(len(B["net"].index.difference(D)))}
    d = (B["net"].reindex(D) - A["net"].reindex(D)) * 1e4               # bps
    same = A["name"].reindex(D) == B["name"].reindex(D)
    tot_all = (B["net"].mean() - A["net"].mean()) * 1e4                  # incl. day-set diff bucket
    sum_d = d.sum()
    in_b = lambda nm, t: bool(pd.notna(b["rk"].at[t, nm])) if t in b["rk"].index else False  # noqa: E731
    in_a = lambda nm, t: bool(pd.notna(a["rk"].at[t, nm])) if t in a["rk"].index else False  # noqa: E731
    cls = pd.Series("same", index=D)
    for t in D[~same.to_numpy()]:
        na, nb = A["name"].at[t], B["name"].at[t]
        cls.at[t] = "a_removed" if not in_b(na, t) else ("b_entrant" if not in_a(nb, t) else "other")
    W = cls != "same"
    sgn = np.sign(sum_d) or 1.0
    contrib = (d[W] * sgn).sort_values(ascending=False)
    cum = contrib.cumsum() / contrib.sum() if contrib.sum() else contrib * np.nan

    def need(q):
        hit = np.flatnonzero(cum.to_numpy() >= q)
        return int(hit[0] + 1) if len(hit) else None

    rec = {
        "days": int(len(D)), **only,
        "net_a_bps": A["stats"]["net_bps"], "net_b_bps": B["stats"]["net_bps"],
        "delta_bps": float(tot_all),
        "delta_on_D_bps": float(d.mean()),
        "same_days": int((~W).sum()), "switch_days": int(W.sum()),
        "switch_ratio": float(W.mean()),
        "sum_same_over_D_bps": float(d[~W].sum() / len(D)),
        "sum_switch_over_D_bps": float(d[W].sum() / len(D)),
        "share_switch": float(d[W].sum() / sum_d) if sum_d else None,
        "share_same": float(d[~W].sum() / sum_d) if sum_d else None,
        "same_identity_max_abs_bps": float(d[~W].abs().max()) if (~W).any() else 0.0,
        "group_means_bps": {
            "same": {"old": float(A["net"].reindex(D)[~W].mean() * 1e4),
                     "new": float(B["net"].reindex(D)[~W].mean() * 1e4)},
            "switch": {"old": float(A["net"].reindex(D)[W].mean() * 1e4),
                       "new": float(B["net"].reindex(D)[W].mean() * 1e4),
                       "mean_d": float(d[W].mean())}},
        "switch_class": {c: {"days": int((cls == c).sum()),
                             "share_of_delta": float(d[cls == c].sum() / sum_d) if sum_d else None}
                         for c in ("a_removed", "b_entrant", "other")},
        "concentration": {"days_to_50pct": need(0.5), "days_to_80pct": need(0.8),
                          "top10_share": float(cum.iloc[min(9, len(cum) - 1)]) if len(cum) else None,
                          "switch_days_with_sign_against_delta": int((contrib < 0).sum())},
    }
    if single_rk is not None:
        rem = cls == "a_removed"
        rec["a_removed_by_single_fix"] = {
            f: int(sum(1 for t in D[rem.to_numpy()]
                       if t not in r.index or pd.isna(r.at[t, A["name"].at[t]])))
            for f, r in single_rk.items()}
    daily = pd.DataFrame({"name_old": A["name"].reindex(D), "name_new": B["name"].reindex(D),
                          "net_old_bps": A["net"].reindex(D) * 1e4,
                          "net_new_bps": B["net"].reindex(D) * 1e4, "d_bps": d, "class": cls})
    return rec, daily


def roll_null(R) -> dict:
    Y, rk = R["Y"], R["rk"]
    obs = R["as_quoted"]["net"]
    curves, means = [], []
    for o in OFFSETS:
        n = g1.rule_series(Y, rk, 1, N_TOP, roll=o) - COST / 1e4
        means.append(n.mean() * 1e4)
        curves.append((n.reindex(obs.index).fillna(0) * 1e4).cumsum().to_numpy())
    return {"mean": float(np.mean(means)), "p5": float(np.percentile(means, 5)),
            "p95": float(np.percentile(means, 95)), "nulls": [float(x) for x in means],
            "_curves": np.array(curves)}


def figures(res, daily_q, nulls) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    out = []
    # 1. cumulative net vs roll-null band
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, col in (("old", "#888888"), ("full", "#c0392b")):
        n = res[k]["as_quoted"]["net"] * 1e4
        cv = nulls[k]["_curves"]
        ax.fill_between(n.index, np.percentile(cv, 5, axis=0), np.percentile(cv, 95, axis=0),
                        color=col, alpha=0.15, label=f"{k} roll-null 5–95%")
        ax.plot(n.index, n.cumsum(), color=col, lw=1.4,
                label=f"{k} rank#1 net (mean {n.mean():+.2f} bps/day)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("cumulative net, bps (@58.5)")
    ax.set_title("L-TWX02 A' chg×V rank#1 as-quoted: old vs corrected pool")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out.append(os.path.join(FIG_DIR, "fig_cum_null.png")); fig.savefig(out[-1], dpi=120); plt.close(fig)
    # 2. per-year bars: Δ split same/switch + Q1/median of daily net
    dq = daily_q.copy()
    dq["year"] = dq.index.year
    nD = len(dq)
    yrs = sorted(dq["year"].unique())
    sw = [dq.loc[(dq.year == y) & (dq["class"] != "same"), "d_bps"].sum() / nD for y in yrs]
    sm = [dq.loc[(dq.year == y) & (dq["class"] == "same"), "d_bps"].sum() / nD for y in yrs]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(yrs))
    a1.bar(x, sw, color="#c0392b", label="switch days")
    a1.bar(x, sm, bottom=sw, color="#2980b9", label="same-name days")
    a1.set_xticks(x, yrs, rotation=45); a1.axhline(0, color="k", lw=0.6)
    a1.set_ylabel("contribution to Δ (bps/day over all days)")
    a1.set_title(f"Δ full−old = {dq.d_bps.mean():+.2f} bps/day by year"); a1.legend(fontsize=8)
    w = 0.38
    for i, (k, col) in enumerate((("net_old_bps", "#888888"), ("net_new_bps", "#c0392b"))):
        med = [dq.loc[dq.year == y, k].median() for y in yrs]
        q1 = [dq.loc[dq.year == y, k].quantile(0.25) for y in yrs]
        a2.bar(x + (i - 0.5) * w, med, w, color=col, label=f"{k.split('_')[1]} median")
        a2.scatter(x + (i - 0.5) * w, q1, color=col, marker="_", s=120,
                   label=f"{k.split('_')[1]} Q1")
    a2.set_xticks(x, yrs, rotation=45); a2.axhline(0, color="k", lw=0.6)
    a2.set_ylabel("daily net, bps"); a2.set_title("per-year daily net: median (bar) / Q1 (tick)")
    a2.legend(fontsize=7)
    fig.tight_layout()
    out.append(os.path.join(FIG_DIR, "fig_year_bar.png")); fig.savefig(out[-1], dpi=120); plt.close(fig)
    # 3. diagnosis: concentration curve of Δ over switch days
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, col in (("as_quoted", "#c0392b"), ("buyable_only", "#8e44ad")):
        dd = res["_daily"][key]
        dsw = dd.loc[dd["class"] != "same", "d_bps"]
        s = np.sign(dd.d_bps.sum()) or 1.0
        c = (dsw * s).sort_values(ascending=False).cumsum() / (dsw * s).sum()
        ax.plot(np.arange(1, len(c) + 1) / len(dd) * 100, c.to_numpy(), color=col,
                label=f"{key}: {len(dsw)} switch days / {len(dd)}")
    ax.axhline(0.5, ls=":", color="k", lw=0.7); ax.axhline(0.8, ls=":", color="k", lw=0.7)
    ax.axvline(15, ls="--", color="grey", lw=0.8, label="P2 bound 15% of days")
    ax.set_xlabel("switch days, sorted by contribution (% of all days)")
    ax.set_ylabel("cumulative share of Δ")
    ax.set_title("Where the −Δ comes from (same-name days contribute 0 by construction)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.append(os.path.join(FIG_DIR, "fig_concentration.png")); fig.savefig(out[-1], dpi=120); plt.close(fig)
    return out


def main() -> None:
    t0 = time.time()
    assert tuple(common.POOL_FIXES) == FULL, "POOL_FIXES literal changed"
    p, ex, manifest = s1.load_inputs()
    assert manifest == SHA, f"input pin mismatch: {manifest}"
    shape = [len(p.raw_close), p.raw_close.shape[1],
             str(p.raw_close.index.min().date()), str(p.raw_close.index.max().date())]
    unbuy = g1.flags(p, ex)["unbuyable"]
    res = {k: arm(p, ex, fx, unbuy) for k, fx in ARMS.items()}
    single_rk = {}
    for f, fx in SINGLE.items():
        orig = with_fixes(fx)
        try:
            single_rk[f] = g1.universe(p, ex, g1.boards(p)["chg"], "V", N_TOP, pool_def="aprime")[1]
        finally:
            g1.pool_mask = orig
    parent = json.load(open(PARENT_T0))["readings_detail"]
    checks = {}
    for k in ("old", "full", "turnover_raw"):
        for tag, pk in (("as_quoted", "net_bps"), ("buyable_only", "buyable_only_net_bps")):
            checks[f"{k}/{tag}"] = res[k][tag]["stats"]["net_bps"] - parent[k][pk]
    assert all(abs(v) < 1e-9 for v in checks.values()), f"parent T0 mismatch {checks}"
    k1 = {tag: {"value": res["old"][tag]["stats"]["net_bps"], "published": v,
                "diff": res["old"][tag]["stats"]["net_bps"] - v,
                "pass": abs(res["old"][tag]["stats"]["net_bps"] - v) <= K1_TOL}
          for tag, v in PUBLISHED.items()}
    k1b = {tag: {"value": res["full"][tag]["stats"]["net_bps"],
                 "t0": parent["full"][pk], "pass": abs(res["full"][tag]["stats"]["net_bps"]
                                                       - round(parent["full"][pk], 2)) <= K1_TOL}
           for tag, pk in (("as_quoted", "net_bps"), ("buyable_only", "buyable_only_net_bps"))}
    print("K1", k1, "\nK1b", k1b, flush=True)
    if not (all(v["pass"] for v in k1.values()) and all(v["pass"] for v in k1b.values())):
        raise SystemExit("K1/K1b fail -- stop (design.md §7.4)")
    dec, daily = {}, {}
    for arm_k in ("full", "turnover_raw"):
        for tag in ("as_quoted", "buyable_only"):
            dec[f"{arm_k}/{tag}"], daily[f"{arm_k}/{tag}"] = decompose(
                res["old"], res[arm_k], tag, single_rk if arm_k == "full" else None)
            print(arm_k, tag, json.dumps(dec[f"{arm_k}/{tag}"], ensure_ascii=False), flush=True)
    nulls = {k: roll_null(res[k]) for k in ("old", "full")}
    fq, fb = dec["full/as_quoted"], dec["full/buyable_only"]
    pred = {
        "P1": {"full_as_quoted": fq["net_b_bps"], "full_buyable_only": fb["net_b_bps"],
               "signal_old": bool(fq["net_a_bps"] <= 0 and fb["net_a_bps"] <= 0),
               "signal_full": bool(fq["net_b_bps"] <= 0 and fb["net_b_bps"] <= 0),
               "hit": bool(fq["net_b_bps"] <= -10 and fb["net_b_bps"] <= -10
                           and fq["net_a_bps"] <= 0 and fq["net_b_bps"] <= 0)},
        "P2": {"switch_ratio_as_quoted": fq["switch_ratio"],
               "switch_ratio_buyable_only": fb["switch_ratio"], "bound": 0.15,
               "hit": bool(fq["switch_ratio"] <= 0.15)},
        "P3": {"share_switch_as_quoted": fq["share_switch"],
               "share_switch_buyable_only": fb["share_switch"], "bound": 0.70,
               "identity_ok": bool(fq["same_identity_max_abs_bps"] < 1e-9
                                   and fb["same_identity_max_abs_bps"] < 1e-9),
               "hit": bool(fq["share_switch"] >= 0.70)},
        "not_holds": {"share_same_as_quoted": fq["share_same"],
                      "triggered": bool(fq["share_same"] >= 0.50)},
    }
    rows = []
    dq = daily["full/as_quoted"].join(daily["full/buyable_only"].add_suffix("_buyable"))
    dq.index.name = "date"
    dq.to_csv(os.path.join(OUT_DIR, "s1_daily.csv"), float_format="%.6f")
    res["_daily"] = {"as_quoted": daily["full/as_quoted"], "buyable_only": daily["full/buyable_only"]}
    figs = figures(res, daily["full/as_quoted"], nulls)
    for k in ("old", "full", "turnover_raw"):
        for tag in ("as_quoted", "buyable_only"):
            s = res[k][tag]["stats"]
            rows.append({"arm": k, "fixes": list(ARMS[k]), "reading": tag, **{
                x: float(s[x]) for x in ("net_bps", "gross_bps", "t", "med_bps", "pos")},
                "days": int(s["days"])})
    rec = {"campaign_id": CAMPAIGN, "stage": "S1", "lesson": "L-TWX02", "trial": "s1_decomp",
           "reading_def": "g1_baselines: chg@close(t-1) x V, aprime pool, rank#1 net bps/day @58.5; "
                          "buyable-only = rank#1 among non-unbuyable",
           "sample": shape, "k1": k1, "k1b": k1b, "parent_t0_diff": checks,
           "readings": rows, "decomposition": dec, "predictions": pred,
           "roll_null": {k: {x: v for x, v in nulls[k].items() if not x.startswith("_")}
                         for k in nulls},
           "figures": [os.path.relpath(f, CDIR) for f in figs],
           **provenance(), "data_manifest_hash": manifest,
           "runtime_s": round(time.time() - t0, 1),
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    path = os.path.join(OUT_DIR, "s1_decomp.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
    print("predictions", json.dumps(pred, ensure_ascii=False), f"\nwrote {path} {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
