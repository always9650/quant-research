"""well_session1 P3 supplement — is the EXTREMUM clock anchored to UTC or to the US clock?

P1 R5 found the (tiny) diurnal book-depth cycle follows America/New_York, not UTC.  The same DST
natural experiment is applied here to the extremum-occurrence histogram, so the two readings are
directly comparable.  Season-matched placebo (ISO-week parity inside each DST state) included.

Run:  uv run python tools/well_gen/ws1_p3_supp.py
Out:  autoresearch/well_session1/reports/ws1_p3_supp.md (+ ws1_p3_supp.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.ws1_common import REP, md, write_tsv                                     # noqa: E402
from tools.well_gen.ws1_p3_extremum import build_windows, hist_hours, amplitude               # noqa: E402


def lagtest(a, c):
    a = (a - a.mean()) / a.std(); c = (c - c.mean()) / c.std()
    xc = [float(np.mean(a * np.roll(c, k))) for k in range(24)]
    k = int(np.argmax(xc)); k = k - 24 if k > 12 else k
    return round(xc[0], 4), k, round(max(xc), 4)


def main():
    d, _ = build_windows()
    wk = pd.DatetimeIndex(d.t0).isocalendar().week.to_numpy() % 2 == 0
    rows = []
    for tag in ("mfe", "mae"):
        off = d[f"off_{tag}"].to_numpy()
        for clock, col in (("utc", "hour_utc0"), ("ny", "hour_ny0")):
            sh = d[col].to_numpy()
            H = lambda m: (lambda h: h / h.sum())(hist_hours(sh[m], off[m]))
            dst = d.dst.to_numpy()
            c0, k, cb = lagtest(H(dst), H(~dst))
            rows.append(dict(target=tag, clock=clock, split="DST vs STD", corr_lag0=c0, best_lag_h=k, corr_best=cb,
                             amp_dst=round(amplitude(H(dst))[1], 4), amp_std=round(amplitude(H(~dst))[1], 4)))
            for state, m in (("dst", dst), ("std", ~dst)):
                c0, k, cb = lagtest(H(m & wk), H(m & ~wk))
                rows.append(dict(target=tag, clock=clock, split=f"placebo_{state}", corr_lag0=c0,
                                 best_lag_h=k, corr_best=cb, amp_dst=np.nan, amp_std=np.nan))
    t = pd.DataFrame(rows); write_tsv(t, REP / "ws1_p3_supp.tsv")
    out = ["# ws1 P3 補充 — 極值時鐘的 DST 錨定檢定\n",
           "> 與 P1 R5（簿深 profile）同一套檢定，讓兩個讀數可直接對比。\n\n" + md(t, 4) + "\n\n"
           "> UTC 端 lag 0 ⇒ 極值時鐘釘在 UTC；NY 端 lag 0 而 UTC 端 lag −1 ⇒ 跟著美國時鐘。"
           "`placebo_*` = 同一 DST 狀態內以 ISO 週奇偶對切（季節匹配對照），其 lag 應為 0。\n"]
    (REP / "ws1_p3_supp.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
