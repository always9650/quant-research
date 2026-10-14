"""universal/*_1day 延伸到最新收盤（HH-878）：34 標的，新目錄、不覆寫 `universal.npz`。

equity 25 檔：沿用 `equity_fetch.py`（`us_daily.bars`，adj_close/close 還原 OHLC，Volume 原樣）。
crypto 9 檔：`crypto.klines`（1min）→ 日線，UTC 左閉左標，O=first／H=max／L=min／C=last／V=sum，
  無 bar 的日子略過；只收到 `--crypto-end`（含，必須是已收完的 UTC 日）。
格式與 `universal/{SYM}_1day.npy` 逐欄相同：[N,6] float64 = [epoch_sec@00:00UTC, O, H, L, C, V]。

對帳（`--old-dir`）：新舊序列逐標的比：日期集合、OHLCV 逐列，另以日報酬比（還原 level 可能差常數）。

執行：python tools/universal_probe/universal_extend.py --equity-end 2026-10-12 --crypto-end 2026-10-13 \
        --out-dir <新目錄> [--old-dir <解開的 universal/>] [--report <report.json>] [--pack <universal_ext_C.npz>]

`--pack`：寫完 `out_dir` 後，把 `{SYM}_1day.{npy,txt}` 依成員路徑排序打成單一 npz，成員路徑
`<pack 檔名去副檔名>/{name}`；index 只含 path/size/sha256/host（不含 mtime），zip 內時間戳為 numpy 固定值，
所以同樣的資料位元組重打 sha 一致。
"""
from __future__ import annotations

import argparse
import json
import hashlib
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.db import get_engine  # noqa: E402
from modules.us_daily import load_adjusted  # noqa: E402
from tools.data_manifest.model import SourceFile  # noqa: E402
from tools.data_manifest.pack import pack_sha256, write_pack  # noqa: E402
from tools.universal_probe.equity_fetch import COLS, EQUITY_UNIVERSE, START, to_ohlcv_frame, to_universal_npy  # noqa: E402
from tools.universal_probe.resample_ohlcv import UNIVERSE9  # noqa: E402

_CRYPTO_SQL = text("""
SELECT (ts AT TIME ZONE 'UTC')::date AS d,
       (array_agg(open  ORDER BY ts))[1]  AS "Open",
       max(high) AS "High", min(low) AS "Low",
       (array_agg(close ORDER BY ts DESC))[1] AS "Close",
       sum(volume) AS "Volume"
FROM crypto.klines
WHERE symbol = :sym AND ts < (CAST(:end AS date) + 1)::timestamp AT TIME ZONE 'UTC'
GROUP BY 1 ORDER BY 1
""")


def daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    """SQL 結果（欄 d + OHLCV）→ DatetimeIndex 的 float64 OHLCV frame。"""
    df = df.assign(d=pd.to_datetime(df["d"]))
    return df.set_index("d")[["Open", "High", "Low", "Close", "Volume"]].astype("float64")


def crypto_daily(engine, symbol: str, end: date) -> pd.DataFrame:
    return daily_frame(pd.read_sql(_CRYPTO_SQL, engine, params={"sym": symbol.lower(), "end": end}))


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"日期格式須為 YYYY-MM-DD：{value!r}") from None


def check_ends(equity_end: date, crypto_end: date, today: date) -> None:
    """crypto 當日（UTC）bar 未收完；equity 不得晚於今天。"""
    if crypto_end >= today:
        raise ValueError(f"--crypto-end 必須早於今天（UTC {today}），當日 bar 尚未收完：{crypto_end}")
    if equity_end > today:
        raise ValueError(f"--equity-end 不得晚於今天（{today}）：{equity_end}")


def check_old_dir(old_dir: Path, symbols) -> None:
    missing = [f"{s}_1day.npy" for s in symbols if not (old_dir / f"{s}_1day.npy").is_file()]
    if missing:
        raise FileNotFoundError(f"--old-dir 缺檔：{missing}")


def pack_dir(out_dir: Path, symbols, pack_path: Path) -> str:
    """打包 `out_dir` 的 {SYM}_1day.{npy,txt}；成員依 relpath 排序，回傳 pack sha256。"""
    root = pack_path.stem
    members = []
    for name in sorted(f"{s}_1day.{ext}" for s in symbols for ext in ("npy", "txt")):
        path = out_dir / name
        raw = path.read_bytes()
        members.append(SourceFile(host="local", relpath=f"{root}/{name}", size=len(raw),
                                  sha256=hashlib.sha256(raw).hexdigest(), mtime=0.0, abspath=path))
    write_pack(tuple(members), pack_path)
    return pack_sha256(pack_path)


def save(arr: np.ndarray, out_dir: Path, symbol: str) -> None:
    np.save(out_dir / f"{symbol}_1day.npy", arr)
    (out_dir / f"{symbol}_1day.txt").write_text("\n".join(COLS) + "\n")


def reconcile(new: np.ndarray, old: np.ndarray, rtol: float = 1e-9) -> dict:
    """重疊期（舊序列的日期範圍內）逐列對帳。"""
    nd = pd.DataFrame(new, columns=COLS).set_index("Date")
    od = pd.DataFrame(old, columns=COLS).set_index("Date")
    lo, hi = od.index.min(), od.index.max()
    nd = nd.loc[(nd.index >= lo) & (nd.index <= hi)]
    only_old = od.index.difference(nd.index)
    only_new = nd.index.difference(od.index)
    both = od.index.intersection(nd.index)
    a, b = od.loc[both].to_numpy(), nd.loc[both].to_numpy()
    same = np.isclose(a, b, rtol=rtol, atol=0).all(axis=1)
    ratio = b[:, 3] / a[:, 3]  # Close（Date 已是 index：O,H,L,C,V = 0..4，Close = 3）
    out = {
        "old_rows": len(od), "overlap_rows_new": len(nd), "common": len(both),
        "only_in_old": len(only_old), "only_in_new": len(only_new),
        "identical_rows": int(same.sum()), "diff_rows": int((~same).sum()),
    }
    if len(both):
        lr_o = np.diff(np.log(a[:, 3]))
        lr_n = np.diff(np.log(b[:, 3]))
        out["close_ratio_min"], out["close_ratio_max"] = float(ratio.min()), float(ratio.max())
        out["ret_diff_rows"] = int((~np.isclose(lr_o, lr_n, rtol=0, atol=1e-5)).sum())
        out["vol_diff_rows"] = int((~np.isclose(a[:, 4], b[:, 4], rtol=rtol, atol=0)).sum())
        if (~same).any():
            first = both[np.flatnonzero(~same)[0]]
            out["first_diff_date"] = pd.to_datetime(first, unit="s").date().isoformat()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--equity-end", type=parse_date, required=True, help="YYYY-MM-DD，不得晚於今天")
    ap.add_argument("--crypto-end", type=parse_date, required=True, help="YYYY-MM-DD，含端點、必須早於今天（UTC）")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--old-dir", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--pack", type=Path, help="寫完後打包成 .npz（成員路徑 <檔名去副檔名>/{SYM}_1day.*）")
    a = ap.parse_args()
    try:
        check_ends(a.equity_end, a.crypto_end, datetime.now(timezone.utc).date())
        if a.old_dir is not None:
            check_old_dir(a.old_dir, [*EQUITY_UNIVERSE, *UNIVERSE9])
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    engine = get_engine()
    report = {}
    adjusted = load_adjusted(EQUITY_UNIVERSE, start=START, end=a.equity_end, engine=engine)
    series = {s: to_universal_npy(to_ohlcv_frame(adjusted, s)) for s in EQUITY_UNIVERSE}
    for s in UNIVERSE9:
        series[s] = to_universal_npy(crypto_daily(engine, s, a.crypto_end))
    empty = [s for s, arr in series.items() if len(arr) == 0]
    if empty:  # 先全部查完再寫檔：任何標的無資料就不留半套輸出
        ap.error(f"查無資料的標的：{empty}")
    for s, arr in series.items():
        save(arr, a.out_dir, s)
        r = {"rows": len(arr), "start": pd.to_datetime(arr[0, 0], unit="s").date().isoformat(),
             "end": pd.to_datetime(arr[-1, 0], unit="s").date().isoformat()}
        if a.old_dir is not None:
            r["reconcile"] = reconcile(arr, np.load(a.old_dir / f"{s}_1day.npy"))
        report[s] = r
        print(s, json.dumps(r, ensure_ascii=False))
    if a.report:
        a.report.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if a.pack:
        print("pack_sha256", pack_dir(a.out_dir, series, a.pack))


if __name__ == "__main__":
    main()
