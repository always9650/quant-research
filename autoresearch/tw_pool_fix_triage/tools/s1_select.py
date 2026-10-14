"""TWD-DAT-005 S1 §7.4: selection-membership change of small-k zero-parameter carriers.

sel = {(day, picked symbol)}; sel_rate = |sel_old XOR sel_new| / |sel_old|;
R = sel_rate / rate(full, same pool, same days)  (pool sym-diff of the very mask the
carrier ranks inside).  Picks: `score.where(ok).rank(axis=1, ascending=False,
method="first") <= k` -- `tools/tw_strong_move/common.py:107-108` / g3 `topk_daily`.

Carriers are the registry `recipe.selection` of each priority-1 T1 lesson with k <= 10
whose score needs no DB beyond the pinned inputs.  Fixed before the run (not tuned):
  * lesson-level R = MIN over that lesson's carriers (conservative for P2);
  * P2 holds iff R(L-TSM10) >= 2 or R(L-TSM11) >= 2 (card §5 P2, design.md §7.4);
  * L-TSM05/07/08 are reported on the ungated top-10 (the gate only drops whole days);
  * L-BP01's published-board pools need `rank.snapshots_twse` (no pin): tried via
    `tools.tw_board_pool`; on failure recorded as `未測` with the error.
T2 carriers are not here (their picks need a refit -> S3, seed 0, report only).
"""
from __future__ import annotations

import pandas as pd

import tools.tw_xsec.common as common

K = 10
IV_TSM = "2021-03-31..2024-02-15"
TE = "2022-02-18..2024-12-31"
DEV_G3 = "2019-01-29..2024-12-31"


def topk(score: pd.DataFrame, ok: pd.DataFrame, k: int = K) -> pd.DataFrame:
    return score.where(ok).rank(axis=1, ascending=False, method="first").le(k)


def days_in(idx: pd.DatetimeIndex, rng: str) -> pd.DatetimeIndex:
    a, b = rng.split("..")
    return idx[(idx >= a) & (idx <= b)]


def sel_change(score, ok_old, ok_new, days) -> dict:
    a = topk(score, ok_old).reindex(index=days).fillna(False)
    b = topk(score, ok_new).reindex(index=days).fillna(False)
    po = ok_old.reindex(index=days).fillna(False)
    pn = ok_new.reindex(index=days).fillna(False)
    sel_rate = float((a ^ b).values.sum() / max(a.values.sum(), 1))
    pool_rate = float((po ^ pn).values.sum() / max(po.values.sum(), 1))
    per_year = {}
    for y in sorted(set(days.year)):
        m = days.year == y
        so = a[m].values.sum()
        per_year[str(y)] = {"sel_old": int(so), "sel_symdiff": int((a[m] ^ b[m]).values.sum()),
                            "sel_rate": float((a[m] ^ b[m]).values.sum() / max(so, 1)),
                            "pool_rate": float((po[m] ^ pn[m]).values.sum()
                                               / max(po[m].values.sum(), 1))}
    return {"days": [str(days[0].date()), str(days[-1].date()), len(days)],
            "sel_old": int(a.values.sum()), "sel_new": int(b.values.sum()),
            "sel_symdiff": int((a ^ b).values.sum()), "sel_rate": sel_rate,
            "pool_rate_full": pool_rate,
            "R": float(sel_rate / pool_rate) if pool_rate > 0 else None,
            "per_year": per_year}


def scores(p, ex) -> dict:
    v30 = ex["v30"]
    return {
        "mom20": p.adj_close.shift(1) / p.adj_close.shift(21) - 1.0,
        "mom60": p.adj_close.shift(1) / p.adj_close.shift(61) - 1.0,
        "gap": p.adj_open / p.adj_close.shift(1) - 1.0,
        "am_volsurge": v30 / v30.rolling(20).median().shift(1),
    }


_PUB = None


def published_pool(p, board: str):
    """L-BP01 pub_<board>: exchange-published top-100 of t-1 (tools/tw_board_pool)."""
    from tools.tw_board_pool import common as bp
    global _PUB
    if _PUB is None:
        _PUB = bp.load_published(common.get_engine())
    pub = _PUB
    return bp.board_members(pub, board, p, 100)[0]


def run_select(p, ex, M, registry, base) -> dict:
    S = scores(p, ex)
    idx = p.raw_close.index
    noetf = pd.DataFrame(True, index=idx, columns=p.raw_close.columns)
    noetf.loc[:, [c for c in noetf.columns if str(c).startswith("00")]] = False
    ap_o, ap_n = M["aprime"]["old"], M["aprime"]["full"]
    am_o, am_n = M["am_pool"]["old"], M["am_pool"]["full"]
    carriers = {
        "L-TSM10": [("gap", am_o, am_n, DEV_G3), ("gap", am_o, am_n, TE),
                    ("mom20", am_o, am_n, DEV_G3), ("am_volsurge", am_o, am_n, DEV_G3)],
        "L-TSM11": [("gap", am_o, am_n, TE)],
        "L-TSM04:mom20": [("mom20", ap_o, ap_n, IV_TSM)],
        "L-TSM05": [("mom20", ap_o, ap_n, IV_TSM), ("mom60", ap_o, ap_n, IV_TSM)],
        "L-BP06": [("mom20", ap_o & noetf, ap_n & noetf, TE)],
        "L-BP01": [("mom20", ap_o & noetf, ap_n & noetf, TE)],
    }
    out = {"k": K, "rule": __doc__.split("Fixed before the run (not tuned):")[1].strip(),
           "carriers": {}, "lessons": {}, "untested": {}}
    try:
        for b in ("volume", "loss"):
            pb = published_pool(p, b).reindex(index=idx, columns=noetf.columns).fillna(False)
            carriers["L-BP01"].append((f"mom20@pub_{b}", ap_o & noetf & pb, ap_n & noetf & pb, TE))
    except Exception as exc:  # noqa: BLE001 -- record, do not substitute another pool
        out["untested"]["L-BP01:pub_*"] = f"未測：{type(exc).__name__}: {exc}"
    for les, cs in carriers.items():
        rs = []
        for sc, o, n, rng in cs:
            sname = sc.split("@")[0]
            r = sel_change(S[sname], o, n, days_in(idx, rng))
            out["carriers"][f"{les}|{sc}|{rng}"] = r
            if r["R"] is not None:
                rs.append(r["R"])
        out["lessons"][les] = {"R_min": min(rs) if rs else None, "R_max": max(rs) if rs else None,
                               "n_carriers": len(rs)}
    r10, r11 = out["lessons"]["L-TSM10"]["R_min"], out["lessons"]["L-TSM11"]["R_min"]
    out["P2"] = {"R_L-TSM10": r10, "R_L-TSM11": r11,
                 "holds": bool((r10 or 0) >= 2 or (r11 or 0) >= 2),
                 "uniform_le_1": bool(max(r10 or 0, r11 or 0) <= 1)}
    for les, v in out["lessons"].items():
        print(f"{les:16s} R_min {v['R_min']:.2f}  R_max {v['R_max']:.2f}", flush=True)
    print("P2", out["P2"], flush=True)
    return out
