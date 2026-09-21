"""G2 arm-3 Phase 2-B / 2-C: does the nominator get better with more X?

Pre-registered in design.md §5.4 (industry-mapped US) and §5.5 (daily v5),
committed as b6762ae before this ran. Inner-val only.

Every arm is the Phase 0 stage-1 model with a different column set:

    base       the 27 Phase-1 columns
    +ind       27 + 5 industry-mapped US columns        (§5.4)
    junk-ind   27 + the same 5, map permuted across symbols
    +v5        27 + 143 daily-v5 columns                (§5.5)
    junk-v5    27 + 143 N(0,1) columns
    v5-only    143 daily-v5 columns alone

Metrics per fold: AUC, buyable hit@1 / hit@5 (the §5.3.1 rule -- unfiltered hit
is no longer reported), and the economics of the k=5 basket under the holding
simulator with no abstention (hold-sim f=0) plus the Phase 0 full-rotation
accounting. Verdict per arm = better than base in >=3/4 folds on AUC AND hit@5,
and econ lift > the junk arm's |delta|.

    uv run python tools/tw_xsec/g2_feat_arms.py --cache <g2_meta cache> --v5 Datas/tw_xsec_v5_daily.pkl
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.folds import folds  # noqa: E402
from tools.tw_xsec.g2_meta import (M_NOMINATE, N_GRID, ann, full_rotation, hgb,  # noqa: E402
                                   load_all, nominate, simulate, sub)
from tools.tw_xsec.g2_probe import hit_at  # noqa: E402
from tools.tw_xsec.tw_industry import us_map  # noqa: E402
from tools.tw_xsec.us_probe import fetch_alpaca_daily, us_aligned  # noqa: E402

US_SYMS = ["SPY", "QQQ", "SOXX", "SMH", "TSM", "AAPL"]
GRP_CODE = {"other": 0, "semi": 1, "elec": 2, "fin": 3}


def industry_cols(long: pd.DataFrame, dates: pd.DatetimeIndex, permute_seed: int | None):
    """Five industry-mapped columns on the long index. permute_seed -> junk arm."""
    syms = long.index.get_level_values(1).unique()
    m = us_map(syms)
    if permute_seed is not None:
        rng = np.random.default_rng(permute_seed)
        m = pd.DataFrame(m.to_numpy()[rng.permutation(len(m))], index=m.index,
                         columns=m.columns)
    us = np.log(fetch_alpaca_daily(US_SYMS)).diff()
    prior = us_aligned(us, dates, 1)                         # US[t-1]
    prior5 = us_aligned(us.rolling(5).sum(), dates, 1)
    d = long.index.get_level_values(0)
    s = long.index.get_level_values(1)
    which = m.us.reindex(s).to_numpy()
    out = pd.DataFrame(index=long.index)
    pri = prior.reindex(d)
    pri5 = prior5.reindex(d)
    out["us_map"] = np.select([which == u for u in ("SOXX", "AAPL", "SPY")],
                              [pri[u].to_numpy() for u in ("SOXX", "AAPL", "SPY")], np.nan)
    out["us_map_rel"] = out.us_map - pri["SPY"].to_numpy()
    out["us_map_5"] = np.select([which == u for u in ("SOXX", "AAPL", "SPY")],
                                [pri5[u].to_numpy() for u in ("SOXX", "AAPL", "SPY")], np.nan)
    out["grp"] = m.group.reindex(s).map(GRP_CODE).fillna(0).astype(int).to_numpy()
    out["apple"] = m.apple.reindex(s).fillna(False).astype(int).to_numpy()
    return out


def v5_cols(long: pd.DataFrame, v5: pd.DataFrame) -> pd.DataFrame:
    x = v5.reindex(long.index)
    return x


def run_arm(name: str, X: pd.DataFrame, d: dict, cat_mask, rng) -> list[dict]:
    from sklearn.metrics import roc_auc_score
    long = d["long"]
    cols = list(X.columns)
    extra = X[[c for c in X.columns if c not in long.columns]]
    full = long.join(extra, how="left")
    F = folds(len(d["dev"]))
    rows = []
    for fd in F:
        tr = sub(full, d["dev"][fd.inner_train])
        iv = sub(full, d["dev"][fd.inner_val])
        m = hgb(100)
        if cat_mask is not None:
            m.set_params(categorical_features=cat_mask)
        m.fit(tr[cols], tr.y.astype(int))
        s = pd.Series(m.predict_proba(iv[cols])[:, 1], index=iv.index)
        unb = iv.unb.astype(bool).to_numpy()
        sb = s.where(~unb)
        nom = nominate(iv, s, M_NOMINATE)
        Vw = d["V"].loc[d["dev"][fd.inner_val]]
        Ww = d["W"].loc[d["dev"][fd.inner_val]]
        r0, _ = simulate(nom, pd.Series(True, index=nom.index), 5, Vw, Ww)
        rows.append(dict(arm=name, fold=fd.k, auc=roc_auc_score(iv.y.astype(int), s),
                         hit1=hit_at(iv, sb.fillna(-1), 1, 10),
                         hit5=hit_at(iv, sb.fillna(-1), 5, 10),
                         hold0=ann(r0), full=ann(full_rotation(nom, 5, Vw))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--v5", default="Datas/tw_xsec_v5_daily.pkl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="base,+ind,junk-ind,+v5,junk-v5,v5-only")
    a = ap.parse_args()
    data = load_all(a.exec_pkl, a.start, a.cache)
    rng = np.random.default_rng(a.seed)
    v5 = pd.read_pickle(a.v5) if os.path.exists(a.v5) else None
    if v5 is not None:
        v5 = v5.drop(columns=[c for c in ("sym",) if c in v5.columns])
        print(f"v5 daily: {v5.shape}  known_at={v5.attrs.get('known_at')}")
    arms = a.arms.split(",")
    allrows = []
    for N in N_GRID:
        d = data[N]
        long = d["long"]
        base = long[d["cols"]]
        dates = long.index.get_level_values(0).unique()
        ind = industry_cols(long, dates, None)
        ind_j = industry_cols(long, dates, a.seed)
        cat_ind = [False] * len(d["cols"]) + [False, False, False, True, False]
        sets = {
            "base": (base, None),
            "+ind": (pd.concat([base, ind], axis=1), cat_ind),
            "junk-ind": (pd.concat([base, ind_j], axis=1), cat_ind),
        }
        if v5 is not None:
            x5 = v5_cols(long, v5)
            xj = pd.DataFrame(rng.standard_normal(x5.shape), index=x5.index,
                              columns=[f"j{i}" for i in range(x5.shape[1])])
            sets["+v5"] = (pd.concat([base, x5], axis=1), None)
            sets["junk-v5"] = (pd.concat([base, xj], axis=1), None)
            sets["v5-only"] = (x5, None)
        for name in arms:
            if name not in sets:
                continue
            X, cm = sets[name]
            rows = run_arm(name, X, d, cm, rng)
            for r in rows:
                r["N"] = N
            allrows += rows
            t = pd.DataFrame(rows)
            print(f"   N={N:3d} {name:9s} cols={X.shape[1]:3d} | AUC " +
                  " ".join(f"{x:.4f}" for x in t.auc) + f" med {t.auc.median():.4f} | "
                  f"hit@1 med {t.hit1.median():.3f} hit@5 med {t.hit5.median():.3f} | "
                  f"hold0 k=5 med {t.hold0.median():+.1f}% Q1 {t.hold0.quantile(.25):+.1f}% | "
                  f"full-rot {t.full.median():+.1f}%", flush=True)
    T = pd.DataFrame(allrows)
    print("\n=== verdicts (per §5.4 / §5.5): vs base, per fold ===")
    for N in N_GRID:
        b = T[(T.N == N) & (T.arm == "base")].set_index("fold")
        for name, junk in (("+ind", "junk-ind"), ("+v5", "junk-v5"), ("v5-only", "junk-v5")):
            if not ((T.N == N) & (T.arm == name)).any():
                continue
            x = T[(T.N == N) & (T.arm == name)].set_index("fold")
            j = T[(T.N == N) & (T.arm == junk)].set_index("fold")
            d_auc, d_h5 = x.auc - b.auc, x.hit5 - b.hit5
            d_ec, j_ec = (x.hold0 - b.hold0).median(), (j.hold0 - b.hold0).median()
            ok = (d_auc > 0).sum() >= 3 and (d_h5 > 0).sum() >= 3 and d_ec > abs(j_ec)
            print(f"   N={N:3d} {name:8s} dAUC folds>0 {(d_auc>0).sum()}/4 (med {d_auc.median():+.4f}, "
                  f"junk {(j.auc-b.auc).median():+.4f}) | dhit@5 >0 {(d_h5>0).sum()}/4 "
                  f"(med {d_h5.median():+.3f}) | d econ med {d_ec:+.1f}pp vs junk |{j_ec:+.1f}|pp "
                  f"-> {'KEEP' if ok else 'CLOSE'}")
    print("\n   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
