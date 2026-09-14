"""well_sat1 P1 — 84-cell satellite overlay battery on W1 dev segments (spec design.md, frozen 28fdf3b).

Instrument correction (2026-09-14, recorded in the report, gate structure unchanged):
  the pre-registered circular-shift null is biased for path-dependent overlays — the overlay's exposure share is a
  function of the whole segment path (a pullback that never recovers keeps PB on until the end), so
  E[shift null] = E[on_share_i * sumR_i] != drift x E[exposure] even under a martingale. The valid null re-runs the
  rule on surrogate paths (within-segment shuffles of the direction-adjusted TF returns: iid and hour-blocks), which
  keeps each segment's total return and marginal distribution and destroys only the serial order.

cell = arm {PB+, PB-, BO+, BO-} x TF {1,5,15,30,60,120,240 min} x k {0.5, 1, 2}
  R       : direction-adjusted TF simple returns v*(C_{j+1}/C_j - 1), j = 0..m-1 (m = n-1)
  Y       : additive path Y_0 = 0, Y_j = sum_{i<j} R_i (return units); thr = k * ATR0 / C0
  A       : state machine output in {0,1} (PB: overlay_pb, BO: overlay_bo) on Y; a_j = +-0.5 * A_j held over R_j
  dgross  : sum_j a_j R_j ; legs = |Δa| incl. entry and forced end exit ; dnet = dgross - legs*0.5*cost
  null    : N_SURR surrogate re-runs (iid shuffle; block shuffle with 1h blocks) -> per-segment surrogate mean,
            pooled p50/p95 of the cross-segment mean; excess = actual - surrogate mean (iid)
  CI      : per-day (ts) mean of per-segment excess across symbols -> 30-day block bootstrap of the mean (1000 draws)
  gate    : dnet_maker > 0 & dgross > surr p95 (iid & block) & bootstrap CI lo > 0 & years >= 5/7 & syms >= 6/9
            & basket ΔSharpe_maker >= +0.05
  control : PB/BO re-run with the W1 direction flipped (v -> -v), report layer (is the effect W1-conditional?)
Writes reports/wsat1_p1_cells.tsv, reports/wsat1_p1_overlay.md
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wsat1_common import (load_1min, load_segments, tf_bars, segment_matrix, overlay_pb, overlay_bo,   # noqa: E402
                                         legs, shift_gross_all, TFS, KS, REP, UNIVERSE9, MAKER, TAKER, sharpe, md)

N_SURR = 40
N_BOOT = 1000
BOOT_BLOCK_DAYS = 30
SIZE = 0.5
SEED = 20260914


def basket_sharpe(seg: pd.DataFrame, extra: np.ndarray | None) -> float:
    net = seg.core_net_maker.to_numpy() + (0.0 if extra is None else extra)
    daily = pd.Series(net, index=seg.ts.to_numpy()).groupby(level=0).mean()
    return sharpe(daily)


def additive_path(R: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(R, axis=1)], axis=1)


def shuffle_rows(R: np.ndarray, rng, block: int) -> np.ndarray:
    n, m = R.shape
    if block <= 1:
        keys = rng.random((n, m))
        return R[np.arange(n)[:, None], np.argsort(keys, axis=1)]
    nb = m // block
    head = R[:, :nb * block].reshape(n, nb, block)
    keys = rng.random((n, nb))
    head = head[np.arange(n)[:, None], np.argsort(keys, axis=1)].reshape(n, nb * block)
    return np.concatenate([head, R[:, nb * block:]], axis=1)


def run_arm(fam: str, Y: np.ndarray, R: np.ndarray, thr: np.ndarray):
    A = (overlay_pb if fam == "PB" else overlay_bo)(Y, thr)[:, :R.shape[1]]
    return A, (A * R).sum(axis=1), legs(A)


def block_boot_ci(e: np.ndarray, ts: np.ndarray, rng) -> tuple[float, float]:
    day = pd.Series(e, index=ts).groupby(level=0).mean().sort_index()
    x = day.to_numpy(); n = len(x); b = BOOT_BLOCK_DAYS
    nblk = int(np.ceil(n / b))
    starts = rng.integers(0, n - b + 1, size=(N_BOOT, nblk))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(N_BOOT, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t0 = time.time()
    REP.mkdir(parents=True, exist_ok=True)
    seg = load_segments()
    rng = np.random.default_rng(SEED)
    paths = {s: load_1min(s) for s in UNIVERSE9}
    base_sh = basket_sharpe(seg, None)
    rows = []
    for tf in TFS:
        Cs, atrs, segidx = [], [], []
        for sym in UNIVERSE9:
            g = seg[seg.sym == sym]
            C, atr0, keep = segment_matrix(g, tf_bars(paths[sym], tf), tf)
            Cs.append(C[keep]); atrs.append(atr0[keep]); segidx.append(g.index.to_numpy()[keep])
        C = np.concatenate(Cs); atr0 = np.concatenate(atrs); si = np.concatenate(segidx)
        S = seg.loc[si]
        v = S.sig1.to_numpy()
        R = v[:, None] * (C[:, 1:] / C[:, :-1] - 1.0)
        m = R.shape[1]; n_kept = len(S)
        thr_rel = atr0 / C[:, 0]
        block = max(1, 60 // tf)
        Y = additive_path(R)
        for fam in ("PB", "BO"):
            for k in KS:
                thr = k * thr_rel
                A, g_act, L = run_arm(fam, Y, R, thr)
                # ── surrogate nulls: iid and 1h-block shuffles, rule re-run ──
                surr = {}
                for tag, blk in (("iid", 1), ("blk", block)):
                    gs = np.empty((N_SURR, n_kept)); ls = np.empty(N_SURR)
                    for d in range(N_SURR):
                        Rs = shuffle_rows(R, rng, blk)
                        _, gsd, lsd = run_arm(fam, additive_path(Rs), Rs, thr)
                        gs[d] = gsd; ls[d] = lsd.mean()
                    surr[tag] = (gs, ls)
                # ── flipped-direction control (report layer) ──
                Rf = -R
                _, g_flip, L_flip = run_arm(fam, additive_path(Rf), Rf, thr)
                gsf = np.empty((N_SURR, n_kept))
                for d in range(N_SURR):
                    Rs = shuffle_rows(Rf, rng, 1)
                    _, gsf[d], _ = run_arm(fam, additive_path(Rs), Rs, thr)
                # ── biased circular-shift null kept for the record ──
                G = shift_gross_all(A, R)
                sh = rng.integers(1, m, size=(200, n_kept))
                shift_p50 = float(np.median(G[np.arange(n_kept)[None, :], sh].mean(axis=1)))
                on_share = A.mean(axis=1); active = A.sum(axis=1) > 0
                e_iid = g_act - surr["iid"][0].mean(axis=0)
                for sign, arm in ((+1.0, fam + "+"), (-1.0, fam + "-")):
                    dg = sign * g_act * SIZE
                    dn_mk = dg - L * SIZE * MAKER; dn_tk = dg - L * SIZE * TAKER
                    pooled_iid = sign * surr["iid"][0].mean(axis=1) * SIZE       # (N_SURR,)
                    pooled_blk = sign * surr["blk"][0].mean(axis=1) * SIZE
                    e = sign * e_iid * SIZE
                    lo, hi = block_boot_ci(e, S.ts.to_numpy(), rng)
                    yr = pd.Series(dn_mk, index=S.year.to_numpy()).groupby(level=0).mean()
                    sy = pd.Series(dn_mk, index=S.sym.to_numpy()).groupby(level=0).mean()
                    extra = np.zeros(len(seg)); extra[si] = dn_mk
                    dsh = basket_sharpe(seg, extra) - base_sh
                    flip_g = sign * g_flip.mean() * SIZE; flip_null = sign * gsf.mean(axis=1) * SIZE
                    r = dict(arm=arm, tf=tf, k=k, n_seg=n_kept, active_share=float(active.mean()), on_share=float(on_share.mean()),
                             legs=float(L.mean()), dgross=float(dg.mean() * 1e4),
                             surr_iid_p50=float(np.median(pooled_iid) * 1e4), surr_iid_p95=float(np.percentile(pooled_iid, 95) * 1e4),
                             surr_blk_p50=float(np.median(pooled_blk) * 1e4), surr_blk_p95=float(np.percentile(pooled_blk, 95) * 1e4),
                             excess=float(e.mean() * 1e4), ci_lo=lo * 1e4, ci_hi=hi * 1e4,
                             dnet_maker=float(dn_mk.mean() * 1e4), dnet_taker=float(dn_tk.mean() * 1e4),
                             surr_legs=float(surr["iid"][1].mean()), shift_p50_biased=float(sign * shift_p50 * SIZE * 1e4),
                             years_pos=int((yr > 0).sum()), n_years=int(len(yr)), syms_pos=int((sy > 0).sum()), dsharpe_maker=float(dsh),
                             flip_dgross=float(flip_g * 1e4), flip_excess=float((flip_g - flip_null.mean()) * 1e4),
                             flip_surr_p95=float(np.percentile(flip_null, 95) * 1e4))
                    r["stat_alive"] = bool(r["dgross"] > r["surr_iid_p95"] and r["dgross"] > r["surr_blk_p95"])
                    r["gate"] = bool(r["dnet_maker"] > 0 and r["stat_alive"] and lo > 0 and r["years_pos"] >= 5
                                     and r["syms_pos"] >= 6 and r["dsharpe_maker"] >= 0.05)
                    rows.append(r)
                    print(f"tf={tf:3d} {arm} k={k}: legs {L.mean():.2f} dgross {r['dgross']:+.2f} surr_iid p50 {r['surr_iid_p50']:+.2f} p95 {r['surr_iid_p95']:+.2f} "
                          f"blk p95 {r['surr_blk_p95']:+.2f} excess {r['excess']:+.2f} CI[{lo*1e4:+.2f},{hi*1e4:+.2f}] net_mk {r['dnet_maker']:+.2f} "
                          f"flip_exc {r['flip_excess']:+.2f} yrs {r['years_pos']}/{r['n_years']} syms {r['syms_pos']} dSh {dsh:+.3f} "
                          f"{'GATE' if r['gate'] else ''} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(REP / "wsat1_p1_cells.tsv", sep="\t", index=False, float_format="%.4f")
    write_report(D, base_sh, len(seg))


def write_report(D: pd.DataFrame, base_sh: float, n_total: int):
    L = ["# well_sat1 P1 — 衛星 overlay 84 cells（W1 dev 段；零訓練）", "",
         f"母體 W1 dev 段 {n_total}；core basket Sharpe(maker) = {base_sh:+.3f}。單位 bps/段（含 a≡0 段）；overlay 大小 0.5。",
         f"null = 段內替身重跑（iid / 1h-block shuffle 各 {N_SURR} 次）；excess = 實際 − iid 替身均值；CI = 逐日跨幣平均之 30 日 block bootstrap 95%。",
         "gate = dnet_maker>0 ∧ dgross > 兩種替身 p95 ∧ CI lo>0 ∧ 年≥5/7 ∧ 幣≥6/9 ∧ ΔSharpe≥+0.05。`shift_p50_biased` = 預註冊 circular-shift null（已證有偏，僅記錄）。",
         "`flip_*` = 方向翻轉對照（v→−v 後重跑同規則）。", ""]
    L += [f"- 過經濟 gate 的 cell：**{int(D.gate.sum())}/84**；統計活（gross > 兩種替身 p95）：{int(D.stat_alive.sum())}/84", ""]
    cols = ["tf", "k", "legs", "on_share", "dgross", "surr_iid_p50", "surr_iid_p95", "surr_blk_p95", "excess", "ci_lo", "ci_hi",
            "dnet_maker", "dnet_taker", "shift_p50_biased", "flip_excess", "flip_surr_p95", "years_pos", "syms_pos", "dsharpe_maker", "stat_alive", "gate"]
    for arm in ("PB+", "PB-", "BO+", "BO-"):
        L += [f"## {arm}", "", md(D[D.arm == arm][cols], nd=2), ""]
    (REP / "wsat1_p1_overlay.md").write_text("\n".join(L))
    print(f"gate {int(D.gate.sum())}/84  stat_alive {int(D.stat_alive.sum())}/84")


if __name__ == "__main__":
    main()
