"""wf1_funding_supp — W1/W1v2/R2 資金費率成本實算（funding-adjusted 會計補充）。

背景：wf1 讀數（與全 saga 回測）只計 maker/taker 手續費（× |Δpos|），未計永續
funding。用戶 2026-09-01 裁決：funding 可實算、先行納入使研究更貼近 live-forward；
滑價留 live 實測；容量/衝擊不計。

紀律聲明：frozen 窗（2024-12-11 → 2026-06-11）已於 2026-08-31 消費。本補充是
「已消費 tape 上的成本會計精修」，非新的 frozen 讀取，不得回頭改配方；若
funding-adjusted 讀數翻轉 D1/D2 決策方向，如實記錄並交用戶裁決。

會計：pos 於段 (ts, ts+24h] 恆定（ts=bar open；訊號於 close(ts+4h) 成立），
funding 事件窗 = (ts+4h, ts+28h]；段拖累 = pos × Σ rate（多頭付正費率）。
永續上市前的段 funding 缺值以 0 計並回報覆蓋率。

執行：uv run python tools/well_gen/wf1_funding_supp.py
輸出：autoresearch/well_frozen1/reports/wf1_funding.tsv + console
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import DATA_DIR, UNIVERSE9, load_close  # noqa: E402
from tools.well_gen.wf1_run import (  # noqa: E402
    DEV_END, H, L168, MAKER, TAKER, SEG_PER_YEAR,
    arm_net, build_segments_full, fit_keep_frozen, sharpe,
)

REP = ROOT / "autoresearch" / "well_frozen1" / "reports"
BAR = pd.Timedelta(hours=4)
HOLD = pd.Timedelta(hours=24)


def load_funding(symbol: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"funding_{symbol}.csv", parse_dates=["funding_time_utc"])
    t = df.funding_time_utc.dt.floor("h")  # 去除 ms 抖動
    return pd.Series(df.rate.to_numpy(), index=t).groupby(level=0).sum().sort_index()


def seg_funding_sum(ts: pd.DatetimeIndex, fund: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """每段 (ts+4h, ts+28h] 內 funding rate 總和與事件覆蓋數。"""
    ft = fund.index.to_numpy()
    cum = np.concatenate([[0.0], np.cumsum(fund.to_numpy())])
    cnt = np.arange(len(ft) + 1, dtype=float)
    lo = np.searchsorted(ft, (ts + BAR).to_numpy(), side="right")
    hi = np.searchsorted(ft, (ts + BAR + HOLD).to_numpy(), side="right")
    return cum[hi] - cum[lo], cnt[hi] - cnt[lo]


def stats_row(name: str, ser: pd.Series, note: str = "") -> dict:
    return {"arm": name, "sharpe": round(sharpe(ser), 3),
            "ann_pct": round(float(ser.mean() * SEG_PER_YEAR * 100), 1),
            "n_seg": len(ser), "note": note}


def w_arms(rows: list):
    d = fit_keep_frozen(build_segments_full())
    fund = {s: load_funding(s) for s in UNIVERSE9}
    fsum = np.empty(len(d))
    fcnt = np.empty(len(d))
    for s, g in d.groupby("sym"):
        fs, fc = seg_funding_sum(pd.DatetimeIndex(g.ts), fund[s])
        fsum[g.index], fcnt[g.index] = fs, fc
    d["fund_sum"], d["fund_cnt"] = fsum, fcnt

    for name, (sz, ag, kp) in {"W1_overlay": (True, False, False),
                               "W1v2_full": (True, True, True)}.items():
        net, pos = arm_net(d, sz, ag, kp)
        drag = pos * d.fund_sum.to_numpy()
        dd = d.assign(net=net, net_f=net - drag, drag=drag, pos=pos)
        for win, m in [("dev", dd.ts < DEV_END), ("frozen", dd.ts >= DEV_END)]:
            sub = dd[m]
            b = sub.groupby("ts").net.mean()
            bf = sub.groupby("ts").net_f.mean()
            drag_ann = float((b - bf).mean() * SEG_PER_YEAR * 100)
            cov = float((sub.fund_cnt > 0).mean())
            rows.append(stats_row(f"{name}_{win}", b, "no-funding（對照）"))
            rows.append(stats_row(f"{name}_{win}_fadj", bf,
                                  f"funding drag {drag_ann:+.2f}%/yr; cov={cov:.2f}"))
            if win == "frozen":
                for yr, seg in bf.groupby(bf.index.year):
                    rows.append(stats_row(f"{name}_fadj_y{yr}", seg, "yearly"))


def r2_arm(rows: list):
    btc = load_close("BTCUSDT", "4hour")
    eth = load_close("ETHUSDT", "4hour")
    rb, re_ = np.log(btc).diff(), np.log(eth).diff()
    sig_b = rb.ewm(span=180, min_periods=60).std()
    fund = {s: load_funding(s) for s in UNIVERSE9}
    for tag, cost in [("maker", MAKER), ("taker", TAKER)]:
        parts, parts_f = [], []
        for a in [s for s in UNIVERSE9 if s != "BTCUSDT"]:
            c = load_close(a, "4hour")
            arr = c.to_numpy()
            pi = np.arange(L168, len(arr) - H, H)
            idx = c.index[pi]
            x = (rb + re_).reindex(idx)
            s = -np.sign(np.nan_to_num(x.to_numpy(), nan=0.0))
            gate = (rb.abs().reindex(idx) > 1.5 * sig_b.reindex(idx)).fillna(False).to_numpy()
            s = np.where(gate, s, 0.0)
            fwd = arr[pi + H] / arr[pi] - 1.0
            prev = np.concatenate([[0.0], s[:-1]])
            net = s * fwd - np.abs(s - prev) * cost
            fs, _ = seg_funding_sum(idx, fund[a])
            drag = s * fs
            parts.append(pd.DataFrame({"ts": idx, "net": net}).dropna())
            parts_f.append(pd.DataFrame({"ts": idx, "net": net - drag}).dropna())
        b = pd.concat(parts).groupby("ts").net.mean()
        bf = pd.concat(parts_f).groupby("ts").net.mean()
        for win, lo in [("dev", None), ("frozen", DEV_END)]:
            bb = b if lo is None else b[b.index >= lo]
            bbf = bf if lo is None else bf[bf.index >= lo]
            if lo is None:
                bb, bbf = b[b.index < DEV_END], bf[bf.index < DEV_END]
            drag_ann = float((bb.mean() - bbf.mean()) * SEG_PER_YEAR * 100)
            rows.append(stats_row(f"R2_{tag}_{win}", bb, "no-funding（對照）"))
            rows.append(stats_row(f"R2_{tag}_{win}_fadj", bbf, f"funding drag {drag_ann:+.2f}%/yr"))
        if tag == "maker":
            fzf = bf[bf.index >= DEV_END]
            for yr, seg in fzf.groupby(fzf.index.year):
                rows.append(stats_row(f"R2_maker_fadj_y{yr}", seg, "yearly"))


def main():
    REP.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    w_arms(rows)
    r2_arm(rows)
    out = pd.DataFrame(rows)
    out.to_csv(REP / "wf1_funding.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
