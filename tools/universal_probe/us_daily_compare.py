"""HH-670 對照驗證：`us_daily.bars`（讀庫＋`adj_close/close` 還原）vs 兩條舊路徑。

兩條舊路徑**分開比**，不混成一個基準：

  --npy-dir  舊 yfinance `auto_adjust=True` 的 `Datas/universal/{SYM}_1day.npy`（equity_fetch.py）
  --pkl      舊 Alpaca `adjustment="all"` 的 `Datas/us_daily.pkl`（us_probe.py；只有收盤）

區間＝兩邊重疊且 ≤ `--end`。每檔回報：列數差、日期集合差、`max/mean |Δclose/close|`、
日報酬 `max |Δ|`，npy 另加 Volume 中位比（舊/新，看量的口徑是否一致）。
level 差含 as-of 錨點不同（兩次擷取之間的股利會把整段歷史乘上一個常數），
所以判讀以日報酬差為準，level 差另列。

    uv run python tools/universal_probe/us_daily_compare.py --end 2026-10-09 \\
        --npy-dir Datas/universal [--pkl Datas/us_daily.pkl] [--md out.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.us_daily import load_adjusted  # noqa: E402
from tools.universal_probe.equity_fetch import EQUITY_UNIVERSE  # noqa: E402


def compare_one(new: pd.DataFrame, old: pd.DataFrame, end: str) -> dict:
    """new／old：DatetimeIndex，含 `close`（old 可另含 `volume`）。只看重疊區間。"""
    lo = max(new.index.min(), old.index.min())
    hi = min(new.index.max(), old.index.max(), pd.Timestamp(end))
    n, o = new.loc[lo:hi], old.loc[lo:hi]
    missing, extra = o.index.difference(n.index), n.index.difference(o.index)
    common = n.index.intersection(o.index)
    nc, oc = n.loc[common, "close"], o.loc[common, "close"]
    rel = (nc / oc - 1).abs()
    dret = (nc.pct_change() - oc.pct_change()).abs()
    row = {
        "range": f"{lo.date()}~{hi.date()}", "rows_old": len(o), "rows_new": len(n),
        "d_rows": len(n) - len(o),
        "missing": len(missing), "extra": len(extra),
        "missing_eg": ",".join(d.strftime("%Y-%m-%d") for d in missing[:3]),
        "extra_eg": ",".join(d.strftime("%Y-%m-%d") for d in extra[:3]),
        "max_rel": rel.max(), "mean_rel": rel.mean(),
        "max_dret": dret.max(), "argmax_dret": dret.idxmax().strftime("%Y-%m-%d"),
        "n_dret_gt_1e-3": int((dret > 1e-3).sum()),
    }
    if "volume" in o and "volume" in n:
        row["vol_ratio_med"] = float((o.loc[common, "volume"] / n.loc[common, "volume"]).median())
    return row


def load_npy(path: Path) -> pd.DataFrame:
    a = np.load(path)
    idx = pd.to_datetime(a[:, 0], unit="s")
    return pd.DataFrame({"close": a[:, 4], "volume": a[:, 5]}, index=idx)


def to_md(df: pd.DataFrame, title: str) -> str:
    fmt = {"max_rel": "{:.2e}", "mean_rel": "{:.2e}", "max_dret": "{:.2e}", "vol_ratio_med": "{:.4f}"}
    out = df.copy()
    for c, f in fmt.items():
        if c in out:
            out[c] = out[c].map(f.format)
    cols = ["symbol", *out.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in zip(out.index, out.values)]
    return f"### {title}\n\n" + "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", required=True)
    ap.add_argument("--npy-dir", type=Path)
    ap.add_argument("--pkl", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    parts = []
    if a.npy_dir:
        adj = load_adjusted(EQUITY_UNIVERSE, end=a.end)
        rows = {}
        for s in EQUITY_UNIVERSE:
            new = adj[adj.symbol == s].set_index("date")[["close", "volume"]]
            rows[s] = compare_one(new, load_npy(a.npy_dir / f"{s}_1day.npy"), a.end)
        parts.append(to_md(pd.DataFrame(rows).T, "舊 yfinance auto_adjust=True npy vs us_daily.bars"))
    if a.pkl:
        old = pd.read_pickle(a.pkl)
        syms = list(old.columns)
        adj = load_adjusted(syms, end=a.end)
        rows = {}
        for s in syms:
            new = adj[adj.symbol == s].set_index("date")[["close"]]
            rows[s] = compare_one(new, old[[s]].dropna().rename(columns={s: "close"}), a.end)
        parts.append(to_md(pd.DataFrame(rows).T, "舊 Alpaca adjustment=all pkl vs us_daily.bars"))
    text = "\n".join(parts)
    print(text)
    if a.md:
        a.md.write_text(text)


if __name__ == "__main__":
    main()
