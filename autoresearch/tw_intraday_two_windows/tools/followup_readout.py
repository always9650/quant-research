"""TWI-REG-001 follow-up readout (HH-2465): A table, B distributions, C winner description + search + shuffle null."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autoresearch.tw_intraday_two_windows.tools.readout import pm_t_mask, row  # noqa: E402
from autoresearch.tw_intraday_two_windows.tools.run import COST_BPS, OUT, stats  # noqa: E402

A_COND = {"v20": lambda t: t.v20 >= 1.0, "vlate": lambda t: t.vlate >= 0.5, "pos": lambda t: t.pos >= 0.5,
          "reb": lambda t: t.reb >= 0.5, "v20pos": lambda t: (t.v20 >= 1.0) & (t.pos >= 0.5)}
QS = (10, 25, 50, 75, 90)
TRAIN, VAL = (2019, 2022), (2023, 2024)
FEATS = ["gap", "runup", "boxw", "vr", "v20", "vlate", "pos", "reb", "e", "dlim", "lpx", "vol20", "amt_rk", "mkt", "on"]
VOLATILITY_FEATS = {"boxw", "vol20", "gap", "runup", "dlim"}
N_PERM = 200
MIN_N, MIN_FRAC = 300, 0.05
CANON = "grid_box_m2_c1"
FOLLOWUP_GROUPS = ("A_cond", "C_rule")


def yr(t: pd.DataFrame, span: tuple[int, int]) -> pd.DataFrame:
    y = t.date.dt.year
    return t[(y >= span[0]) & (y <= span[1])]


# ---------------------------------------------------------------- A
def a_tables(am: pd.DataFrame, prov: dict) -> tuple[list[dict], pd.DataFrame]:
    rows, diffs = [], []
    for cell, t in am.groupby("cell", sort=False):
        base = stats(t)
        for name, f in A_COND.items():
            m = f(t).fillna(False).to_numpy()
            w, c = stats(t[m]), stats(t[~m])
            wv = stats(yr(t[m], VAL))
            diffs.append(dict(cell=cell, cond=name, pass_rate=m.mean(), n=w["n"], base=base["gross_bps"],
                              with_=w["gross_bps"], comp=c["gross_bps"], diff=w["gross_bps"] - base["gross_bps"],
                              with_minus_comp=w["gross_bps"] - c["gross_bps"], val_gross=wv["gross_bps"],
                              years_pos=sum(v > 0 for v in w["years"].values()),
                              **{f"d{y}": w["years"].get(y, np.nan) - base["years"].get(y, np.nan)
                                 for y in range(2019, 2025)}))
            spec = cell.removeprefix("grid_").replace("_", "/")
            rows.append(row(f"A_{cell.removeprefix('grid_')}_{name}", "A_cond", "R1", "pool", f"{spec}+{name}",
                            "box", "am", w, prov))
    return rows, pd.DataFrame(diffs)


def identity_check(am: pd.DataFrame) -> float:
    """Recomputed original 12 R1 cells must equal the gross already in t0.tsv (same code path)."""
    old = pd.read_csv(os.path.join(OUT, "t0.tsv"), sep="\t").set_index("trial").gross_bps
    new = am.groupby("cell").apply(lambda t: stats(t)["gross_bps"])
    return float((new - old.reindex(new.index)).abs().max())


# ---------------------------------------------------------------- B
def r5_legs(am: pd.DataFrame, p44: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    a = am[am.cell == CANON].sort_values(["date", "e", "amt_sig"], ascending=[True, True, False])
    a = a.groupby("date").head(1)
    top20 = p44[p44.rk_amt <= 20]
    b = top20[pm_t_mask(top20, "R3v15")].sort_values(["date", "amt_tau"], ascending=[True, False])
    b = b.groupby("date").head(1)
    day = pd.concat([a.set_index("date").ret, b.set_index("date").ret], axis=1).mean(axis=1)
    return a, b, day


def dist_rows(name: str, trade: pd.Series | None, day: pd.Series) -> list[dict]:
    out = []
    for level, s in (("trade", trade), ("day", day)):
        if s is None:
            continue
        years = s.index.year if level == "day" else s.index.to_series().dt.year.to_numpy()
        for y, g in [("all", s)] + list(s.groupby(years)):
            q = np.percentile(g.to_numpy(), QS) * 1e4
            out.append(dict(cell=name, level=level, year=y, n=len(g), mean=g.mean() * 1e4,
                            **{f"g_p{p}": v for p, v in zip(QS, q)},
                            **{f"n_p{p}": v - COST_BPS for p, v in zip(QS, q)}))
    return out


def distributions(am: pd.DataFrame, pm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sets = {c: t for c, t in am.groupby("cell", sort=False)}
    p44 = pm
    for n in (20, 50):
        for v in ("R3v15", "R3v20"):
            sets[f"grid_R3_N{n}_{v}"] = p44[(p44.rk_amt <= n) & pm_t_mask(p44, v)]
    for cell, t in am.groupby("cell", sort=False):
        for name, f in A_COND.items():
            sets[f"A_{cell.removeprefix('grid_')}_{name}"] = t[f(t).fillna(False).to_numpy()]
    rows = []
    for name, t in sets.items():
        rows += dist_rows(name, t.set_index("date").ret, t.groupby("date").ret.mean())
    a, b, day = r5_legs(am, p44)
    legs = pd.concat([a, b]).set_index("date").ret.sort_index()
    rows += dist_rows("R5_two_per_day", legs, day)
    return pd.DataFrame(rows), dict(sets=sets, r5_day=day)


# ---------------------------------------------------------------- C
def smd(x: pd.DataFrame, flag: np.ndarray) -> pd.Series:
    a, b = x[flag], x[~flag]
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / sd.where(sd > 0)


def masks(x: np.ndarray, qs: tuple[int, ...], xtr: np.ndarray) -> tuple[np.ndarray, list]:
    """Boolean (m, n) masks for each (feature, quantile threshold from train, >= / <=); NaN -> False."""
    ms, spec = [], []
    for j in range(x.shape[1]):
        col = xtr[:, j]
        col = col[np.isfinite(col)]
        if len(col) == 0 or np.nanstd(col) == 0:
            continue
        for q in qs:
            thr = np.percentile(col, q)
            for op in (">=", "<="):
                with np.errstate(invalid="ignore"):
                    m = x[:, j] >= thr if op == ">=" else x[:, j] <= thr
                ms.append(m & np.isfinite(x[:, j]))
                spec.append((j, q, op, thr))
    return np.array(ms), spec


def search(ms1, ms2, spec2_feat, r: np.ndarray, min_n: int) -> tuple[str, int, int, float]:
    """Best single (deciles) or pair (quintiles, different features) rule by mean train return."""
    s1, c1 = ms1 @ r, ms1.sum(1).astype(float)
    m1 = np.where(c1 >= min_n, s1 / np.maximum(c1, 1), -np.inf)
    w = ms2.astype(np.float32)
    s2, c2 = (w * r.astype(np.float32)) @ w.T, w @ w.T
    ok = (c2 >= min_n) & (spec2_feat[:, None] != spec2_feat[None, :])
    m2 = np.where(ok, s2 / np.maximum(c2, 1), -np.inf)
    i1, (i2, j2) = int(np.argmax(m1)), np.unravel_index(int(np.argmax(m2)), m2.shape)
    if m1[i1] >= m2[i2, j2]:
        return "single", i1, -1, float(m1[i1])
    return "pair", int(i2), int(j2), float(m2[i2, j2])


def n_rules_searched(n_single: int, pair_feat: np.ndarray) -> int:
    """Rules `search()` actually scores: all singles + pairs of masks on *different* features
    (same-feature pairs are excluded there via `spec2_feat`)."""
    n2 = len(pair_feat)
    same = sum(c * (c - 1) // 2 for c in np.unique(pair_feat, return_counts=True)[1])
    return n_single + n2 * (n2 - 1) // 2 - int(same)


def c_population(name: str, t: pd.DataFrame, feats: list[str], rng) -> dict:
    t = t.sort_values("date").reset_index(drop=True)
    tr, va = yr(t, TRAIN), yr(t, VAL)
    xtr, xva = tr[feats].to_numpy(float), va[feats].to_numpy(float)
    rtr, rva = tr.ret.to_numpy(), va.ret.to_numpy()
    p75, p25 = np.percentile(rtr, 75), np.percentile(rtr, 25)
    desc = pd.DataFrame({"smd_win": smd(tr[feats], rtr >= p75), "smd_lose": smd(tr[feats], rtr <= p25),
                         "smd_win_val": smd(va[feats], rva >= np.percentile(rva, 75))})
    m1tr, sp1 = masks(xtr, tuple(range(10, 100, 10)), xtr)
    m2tr, sp2 = masks(xtr, (20, 40, 60, 80), xtr)
    m1va, _ = masks(xva, tuple(range(10, 100, 10)), xtr)
    m2va, _ = masks(xva, (20, 40, 60, 80), xtr)
    feat2 = np.array([s[0] for s in sp2])
    min_n = max(MIN_N, int(MIN_FRAC * len(rtr)))

    def apply(kind, i, j, m1, m2):
        return m1[i] if kind == "single" else m2[i] & m2[j]

    kind, i, j, tr_best = search(m1tr, m2tr, feat2, rtr, min_n)
    sel = apply(kind, i, j, m1va, m2va)
    vsel = va[sel]
    sp = [sp1[i]] if kind == "single" else [sp2[i], sp2[j]]
    rule = " & ".join(f"{feats[s[0]]} {s[2]} q{s[1]} ({s[3]:.4g})" for s in sp)
    null_val, null_tr, null_days = [], [], []
    for _ in range(N_PERM):
        k2, i2, j2, trb = search(m1tr, m2tr, feat2, rng.permutation(rtr), min_n)
        s2 = apply(k2, i2, j2, m1va, m2va)
        null_tr.append(trb * 1e4)
        null_val.append(rva[s2].mean() * 1e4 if s2.any() else np.nan)
        null_days.append(va[s2].groupby("date").ret.mean())
    vd = vsel.groupby("date").ret.mean()
    out = dict(pop=name, rule=rule, n_rules=n_rules_searched(len(sp1), feat2), n_train=len(rtr),
               train_sel_n=int(apply(kind, i, j, m1tr, m2tr).sum()), train_gross=tr_best * 1e4,
               val_n=int(sel.sum()), val_trade_gross=rva[sel].mean() * 1e4, val_hit=float((rva[sel] > 0).mean()),
               val_day_gross=vd.mean() * 1e4, val_base_gross=rva.mean() * 1e4, val_base_hit=float((rva > 0).mean()),
               null_val_p50=float(np.nanpercentile(null_val, 50)), null_val_p95=float(np.nanpercentile(null_val, 95)),
               null_train_p50=float(np.percentile(null_tr, 50)), null_train_p95=float(np.percentile(null_tr, 95)))
    out["gap_to_cost"] = COST_BPS - out["val_trade_gross"]
    out["val_pct_in_null"] = float(np.nanmean(np.array(null_val) < out["val_trade_gross"]))
    return dict(summary=out, desc=desc, val_days=vd, null_days=null_days, null_val=np.array(null_val), sel=vsel)


# ---------------------------------------------------------------- figures
def fig_dist(D: dict, best_a: str) -> None:
    s = D["sets"]
    series = {"R1 box/m2/c1 (trade)": s[CANON], f"R1 box/m2/c1 + {best_a} (trade)": s[f"A_box_m2_c1_{best_a}"],
              "R3 N20/v1.5 (trade)": s["grid_R3_N20_R3v15"]}
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=False)
    for ax, (lab, t) in zip(axs, series.items()):
        g = [grp.ret.to_numpy() * 1e4 for _, grp in t.groupby(t.date.dt.year)]
        box_panel(ax, g, lab)
    d = D["r5_day"]
    box_panel(axs[3], [g.to_numpy() * 1e4 for _, g in d.groupby(d.index.year)], "R5 two-per-day (day)")
    fig.suptitle("Return distribution by year, gross bps (box = P25–P75, whiskers = P10–P90, ◆ = mean)")
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig4_dist.png"), dpi=120), plt.close(fig)


def box_panel(ax, groups, title) -> None:
    ax.boxplot(groups, whis=(10, 90), showfliers=False, labels=list(range(2019, 2025)))
    ax.scatter(range(1, len(groups) + 1), [g.mean() for g in groups], marker="D", color="C3", s=14, zorder=3)
    ax.axhline(COST_BPS, color="r", ls="--", lw=1), ax.axhline(0, color="k", lw=0.6)
    ax.set_title(title, fontsize=9), ax.set_ylabel("bps")


def fig_a(diffs: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    med = diffs.groupby("cond")[[f"d{y}" for y in range(2019, 2025)]].median()
    w = 0.16
    for i, (cond, r) in enumerate(med.iterrows()):
        axs[0].bar(np.arange(6) + (i - 2) * w, r.to_numpy(), w, label=cond)
    axs[0].set_xticks(range(6)), axs[0].set_xticklabels(range(2019, 2025)), axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_title("A: with − without, per year (median of 12 R1 cells)"), axs[0].set_ylabel("bps"), axs[0].legend(fontsize=8)
    piv = diffs.pivot(index="cell", columns="cond", values="with_")
    im = axs[1].imshow(piv.to_numpy(), cmap="RdBu", vmin=-45, vmax=45, aspect="auto")
    axs[1].set_xticks(range(piv.shape[1]), piv.columns), axs[1].set_yticks(range(piv.shape[0]), piv.index, fontsize=7)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        axs[1].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    axs[1].set_title("A: gross bps with condition (cost = 43.5)"), fig.colorbar(im, ax=axs[1], shrink=0.8)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig5_A.png"), dpi=120), plt.close(fig)


def fig_c(C: dict) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    for r, (name, c) in enumerate(C.items()):
        s = c["summary"]
        ax = axs[r, 0]
        ax.hist(c["null_val"][np.isfinite(c["null_val"])], bins=30, color="0.7", label="shuffle-null best rule")
        ax.axvline(s["val_trade_gross"], color="C0", lw=2, label="real best rule")
        ax.axvline(s["val_base_gross"], color="k", ls=":", label="no rule")
        ax.axvline(COST_BPS, color="r", ls="--", label="cost 43.5")
        ax.set_title(f"{name}: 2023–24 per-trade gross", fontsize=9), ax.legend(fontsize=7)
        d = c["desc"].sort_values("smd_win")
        y = np.arange(len(d))
        axs[r, 1].barh(y - 0.2, d.smd_win, 0.4, label="winners (≥P75)")
        axs[r, 1].barh(y + 0.2, d.smd_lose, 0.4, label="losers (≤P25)")
        axs[r, 1].set_yticks(y, d.index, fontsize=7), axs[r, 1].axvline(0, color="k", lw=0.6)
        axs[r, 1].set_title(f"{name}: SMD vs rest, 2019–22", fontsize=9), axs[r, 1].legend(fontsize=7)
        nd = pd.concat([n.reindex(c["val_days"].index.union(n.index)) for n in c["null_days"]], axis=1).fillna(0)
        cum = nd.cumsum() * 1e4
        axs[r, 2].fill_between(cum.index, cum.quantile(0.05, axis=1), cum.quantile(0.95, axis=1), color="0.8",
                               label="null band p5–p95")
        axs[r, 2].plot(c["val_days"].cumsum() * 1e4, color="C0", label="real best rule (gross)")
        axs[r, 2].plot((c["val_days"] - COST_BPS / 1e4).cumsum() * 1e4, color="C0", ls="--", label="real, net 43.5")
        axs[r, 2].set_title(f"{name}: cumulative day-mean, 2023–24 (bps)", fontsize=9), axs[r, 2].legend(fontsize=7)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "fig6_C.png"), dpi=120), plt.close(fig)


# ---------------------------------------------------------------- main
def readout(am: pd.DataFrame, pm: pd.DataFrame, prov: dict) -> None:
    rng = np.random.default_rng(20261129)
    ident = identity_check(am)
    a_rows, diffs = a_tables(am, prov)
    diffs.to_csv(os.path.join(OUT, "a_diff.tsv"), sep="\t", index=False, float_format="%.3f")
    dist, D = distributions(am, pm)
    dist.to_csv(os.path.join(OUT, "dist.tsv"), sep="\t", index=False, float_format="%.2f")
    pops = {"R1_box_m2_c1": (am[am.cell == CANON], FEATS),
            "R3_N50_v1.5": (pm[(pm.rk_amt <= 50) & pm_t_mask(pm, "R3v15")], [f for f in FEATS if f != "e"])}
    C = {n: c_population(n, t, f, rng) for n, (t, f) in pops.items()}
    pd.concat({n: c["desc"] for n, c in C.items()}).to_csv(os.path.join(OUT, "c_smd.tsv"), sep="\t", float_format="%.3f")
    csum = pd.DataFrame([c["summary"] for c in C.values()])
    csum.to_csv(os.path.join(OUT, "c_rules.tsv"), sep="\t", index=False, float_format="%.4f")
    c_rows = [row(f"C_{n}_best", "C_rule", n[:2], "pool", c["summary"]["rule"], "box" if n.startswith("R1") else "1310",
                  "val2023-24", stats(c["sel"]), prov) for n, c in C.items()]
    write_t0(a_rows + c_rows)
    best_a = diffs[diffs.cell == CANON].sort_values("with_").cond.iloc[-1]
    fig_dist(D, best_a), fig_a(diffs), fig_c(C)
    summary = dict(identity_max_abs_bps=ident, a_best=diffs.sort_values("with_").iloc[-1].to_dict(),
                   a_best_val=diffs.sort_values("val_gross").iloc[-1].to_dict(),
                   a_median_diff=diffs.groupby("cond")["diff"].median().to_dict(),
                   a_pass_rate=diffs.groupby("cond").pass_rate.mean().to_dict(),
                   c=csum.to_dict("records"), trials_A=len(a_rows),
                   trials_C_rules=int(csum.n_rules.sum()), prov=prov)
    with open(os.path.join(OUT, "summary_followup.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float, ensure_ascii=False)
    print(json.dumps(summary, default=float, ensure_ascii=False, indent=1))


def write_t0(new_rows: list[dict]) -> None:
    """Idempotent: drop previous follow-up rows, append the new ones (original 153 rows untouched)."""
    path = os.path.join(OUT, "t0.tsv")
    t0 = pd.read_csv(path, sep="\t")
    t0 = t0[~t0.group.isin(FOLLOWUP_GROUPS)]
    pd.concat([t0, pd.DataFrame(new_rows)], ignore_index=True)[t0.columns].to_csv(
        path, sep="\t", index=False, float_format="%.4f")
