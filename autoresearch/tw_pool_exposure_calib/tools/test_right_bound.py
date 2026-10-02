#!/usr/bin/env python
"""s3／s7 的 tw_min.klines 右界測試（stub 掉 pd.read_sql，不連 DB、不讀 Datas/）。

HH-256：`raw_close_panel` / `amount_panel` 原本只有左界，讀到「now」，
同一個 code_hash 在不同執行日拿到不同 panel。涵蓋：

  1. `end=None` → SQL 與 params 與修改前等價（既有行為不變）
  2. `end` 給值 → 追加 `AND ts < :b`，且 `b` = end + 1 天（故 `end` 當日為含）
  3. 右界對合成 ts 的語義：end 當日 09:00～13:30 全留、隔日全排除
     （literal `ts <= :e` 會把 end 當天整天丟掉，所以刻意不用）
  4. 不引入任何時區轉換，GROUP BY 仍是 `(ts)::date`（common.py invariant 3）

HH-264 追補，三項都是「釘住的範圍比標籤宣稱的小」：

  5. s1／s2／s3／s7 四支的 `END` 真的同值——舊版只讀 s3／s7，只改 s1 或 s2 仍會 PASS
  6. `end` 只收日界：帶時間的值曾被默默擴成整日
  7. cache 命中不得蓋掉 `end`：鍵不符或無鍵（右界之前產生的舊 cache）就重算

HH-266 追補：

  8. 日界檢查涵蓋**四支各自的** panel builder——第 6 項過去只跑 s3／s7，
     s1／s2 自己那份 `raw_close_panel` 仍會把 `--end 2026-09-08 11:30` 擴成整日
  9. 拒絕發生在 argparse 層（四支皆然）：舊版要等 `load_panels()` 讀完 exec pkl
     或連上 DB 才丟 `ValueError`，typo 的代價是幾分鐘

執行：uv run python autoresearch/tw_pool_exposure_calib/tools/test_right_bound.py
"""
import argparse
import importlib.util
import inspect
import os
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (PROJECT_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

FAILURES = []

SENTINEL_ENGINE = object()   # 只用來證明 get_engine() 不會被呼叫

# 帶時間的值曾被 `+1 天` 與 `%Y-%m-%d` 默默擴成整個 end 當日：使用者拿到的是多一整天的
# bar，而不是他要的盤中切點。`2026-9-8`／`now` 一併釘住，因為 pd.Timestamp 兩個都收。
BAD_ENDS = ("2026-09-08 11:30", "2026-09-08T11:30", "2026-9-8", "now")

# `end=None` 的查詢，逐字釘住。1.5.1 的原文是 block 形式，這裡只重排了空白以便
# 接上右界；SELECT / FROM / WHERE / GROUP BY 的語義與當時完全相同。
BASELINE_SQL = {
    "s3.raw_close_panel":
        "SELECT symbol, (ts)::date AS d, "
        "(array_agg(close ORDER BY ts DESC))[1] AS px_last "
        "FROM tw_min.klines WHERE ts >= :a GROUP BY symbol, (ts)::date",
    "s7.amount_panel":
        "SELECT symbol, (ts)::date AS d, SUM(amount) AS amt "
        "FROM tw_min.klines WHERE ts >= :a GROUP BY symbol, (ts)::date",
}


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(label)


def load(name):
    """Load `<name>.py` from this directory, reusing an already-imported module.

    The reuse is what makes the `is` checks below order-independent. s1/s2/s7 do
    `from s3_displacement import ...` at import time, so loading one of them first
    puts a module object in `sys.modules` that a plain re-exec would then replace
    with a second one — and the identity checks would FAIL on correct code, for a
    reason that has nothing to do with the code under test.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def capture(fn, **kw):
    """Call a panel builder with pd.read_sql stubbed; return (sql, params, panel)."""
    seen = {}
    rows = pd.DataFrame({"symbol": ["2330", "2330", "1101"],
                         "d": pd.to_datetime(["2026-09-07", "2026-09-08", "2026-09-08"]),
                         "px_last": [1000.0, 1010.0, 30.0],
                         "amt": [1e9, 2e9, 3e8]})

    def stub(sql, con, params=None, **_):
        assert con is SENTINEL_ENGINE, "engine 被換掉了＝get_engine() 被呼叫，測試會連真 DB"
        seen["sql"] = str(sql)
        seen["params"] = dict(params or {})
        return rows.copy()

    real = pd.read_sql
    pd.read_sql = stub
    try:
        panel = fn(SENTINEL_ENGINE, **kw)
    finally:
        pd.read_sql = real
    return seen["sql"], seen["params"], panel


def surviving(sql, params, stamps):
    """Apply the emitted ts predicate in Python: which synthetic bars survive?"""
    lo = pd.Timestamp(params["a"])
    hi = pd.Timestamp(params["b"]) if " AND ts < :b" in sql else None
    return [t for t in stamps if t >= lo and (hi is None or t < hi)]


def main():
    s3 = load("s3_displacement")
    s7 = load("s7_turnover_ground_truth")
    PIN = "2026-09-08"          # 明確傳入的右界，與預設的 END 刻意不同

    # s1／s2 也要真的讀進來比：只比 s3／s7 的話，日後只改 s1 或 s2 的 END 仍會 PASS，
    # 而「campaign 切在同一個邊」已經不成立。import 期只有 os.makedirs，不連 DB。
    s1 = load("s1_pool_intersection")
    s2 = load("s2_reconcile_claim")
    check("s1／s2／s3／s7 的 campaign 右界同值",
          s1.END == s2.END == s3.END == s7.END == "2026-10-02",
          f"s1={s1.END} s2={s2.END} s3={s3.END} s7={s7.END}")

    for label, fn in (("s3.raw_close_panel", s3.raw_close_panel),
                      ("s7.amount_panel", s7.amount_panel)):
        # (1) 預設路徑＝釘住的，不是 opt-in：s4／s5／s6／s8 都是無參數呼叫
        sql_d, params_d, panel_d = capture(fn)
        check(f"{label}: 預設即帶右界（無參數呼叫也被釘住）",
              " AND ts < :b" in sql_d, sql_d)
        check(f"{label}: 預設的 :b = END + 1 天",
              params_d == {"a": "2018-08-01", "b": "2026-10-03"}, str(params_d))
        check(f"{label}: 簽章預設值就是 END",
              inspect.signature(fn).parameters["end"].default == s3.END)

        # (2) end=None 仍是明確的「讀到 now」逃生口，SQL 逐字等於 1.5.1
        sql_n, params_n, _ = capture(fn, end=None)
        check(f"{label}: end=None 的 SQL 逐字等於 1.5.1",
              sql_n == BASELINE_SQL[label], sql_n)
        check(f"{label}: end=None 的 params 只有左界",
              params_n == {"a": "2018-08-01"}, str(params_n))

        # (3) 明確給值時的右界語義
        sql1, params1, panel1 = capture(fn, end=PIN)
        check(f"{label}: :b = end + 1 天（end 當日為含）",
              params1 == {"a": "2018-08-01", "b": "2026-09-09"}, str(params1))
        check(f"{label}: 左界未被動到", params1["a"] == params_n["a"])

        # 右界的實際語義：end 當日的盤中 bar 全留，隔日全排除
        day = [pd.Timestamp(f"{PIN} {t}") for t in ("09:00", "11:15", "13:30")]
        nxt = [pd.Timestamp(f"2026-09-09 {t}") for t in ("09:00", "13:30")]
        kept = surviving(sql1, params1, day + nxt)
        check(f"{label}: end 當日盤中 bar 全部保留", kept == day,
              f"kept={[str(t) for t in kept]}")
        check(f"{label}: 隔日 bar 全部排除", not set(nxt) & set(kept))

        for tag, s in (("預設", sql_d), ("end=None", sql_n), (f"end={PIN}", sql1)):
            check(f"{label}[{tag}]: SQL 無時區轉換",
                  "AT TIME ZONE" not in s.upper() and "timestamptz" not in s.lower(), s)
            check(f"{label}[{tag}]: GROUP BY 仍是 (ts)::date",
                  "GROUP BY symbol, (ts)::date" in s, s)

        # panel 形狀不因右界而改變（同一批 stub 列進來、同樣 pivot 出去）
        check(f"{label}: panel 不受右界參數影響", panel_d.equals(panel1))
        check(f"{label}: panel 仍以日期為 index、sym 為欄",
              list(panel_d.index) == list(pd.to_datetime(["2026-09-07", "2026-09-08"]))
              and sorted(panel_d.columns) == ["1101", "2330"],
              f"{list(panel_d.index)} / {list(panel_d.columns)}")

    # (4) 右界只有日界，而且**四支各自的** builder 都要擋得住。s1／s2 有自己的
    # `--end` 與自己的 `raw_close_panel`，HH-266 之前只有 s3／s7 走 `exclusive_bound`，
    # 「campaign 的右界只接受日界」這句話因此只在一半的腳本上成立。
    for label, fn in (("s1.raw_close_panel", s1.raw_close_panel),
                      ("s2.raw_close_panel", s2.raw_close_panel),
                      ("s3.raw_close_panel", s3.raw_close_panel),
                      ("s7.amount_panel", s7.amount_panel)):
        for bad in BAD_ENDS:
            try:
                capture(fn, end=bad)
                rejected = False
            except ValueError:
                rejected = True
            check(f"{label}: end={bad!r} 被拒（右界只接受 YYYY-MM-DD）", rejected)

    # s1／s2 用的就是 s3 那一支 helper，不是第三、第四份拷貝。`getattr` 而非直接取屬性：
    # 把 s1／s2 換回不 import 它的舊版時，少了預設值這裡會丟 AttributeError 中止整個
    # 測試，(5)～(8) 的回歸一條都跑不到，連尾端的 `N FAILED` 摘要行都印不出來。
    check("s1／s2 的 exclusive_bound 就是 s3 那一支",
          getattr(s1, "exclusive_bound", None) is s3.exclusive_bound
          and getattr(s2, "exclusive_bound", None) is s3.exclusive_bound)

    # (5) 下游 4 支無參數呼叫端：共用同一個 function object ⇒ 連帶吃到釘住的預設。
    # s8 承載 trials.tsv 的 T9／T10（現行結論），是這條的主要理由。
    for mod_name, attrs in (("s4_figures", ("raw_close_panel",)),
                            ("s5_turnover_term", ("raw_close_panel",)),
                            ("s6_displacement_turnover", ("raw_close_panel",)),
                            ("s8_amount_unit_rescue", ("raw_close_panel", "amount_panel"))):
        mod = load(mod_name)
        for attr in attrs:
            shared = s3.raw_close_panel if attr == "raw_close_panel" else s7.amount_panel
            check(f"{mod_name}.{attr} 就是共用的那一支（繼承釘住的預設）",
                  getattr(mod, attr) is shared)

    # (6) cache 命中過去直接讀 pickle、`end` 被無聲忽略：右界之前產生的舊 cache 會讓
    # 「釘住」失效而無任何提示。現在 pickle 連 `end` 一起存，不符就重算。
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "rawpx.pkl")
        built, engines = [], []

        def build(engine, end=None):
            assert engine is SENTINEL_ENGINE
            built.append(end)
            return pd.DataFrame({"2330": [1000.0]})

        def engine_fn():
            engines.append(1)
            return SENTINEL_ENGINE

        s3.cached_panel(path, build, engine_fn, "2026-10-02")
        check("cached_panel: miss → 以 end 建立並寫檔",
              built == ["2026-10-02"] and os.path.exists(path))

        s3.cached_panel(path, build, engine_fn, "2026-10-02")
        check("cached_panel: end 相同 → 命中，不重建也不開 DB 連線",
              built == ["2026-10-02"] and len(engines) == 1, f"built={built}")

        s3.cached_panel(path, build, engine_fn, "2026-09-08")
        check("cached_panel: end 不同 → 重算（不再默默沿用）", built[-1] == "2026-09-08")

        pd.to_pickle(pd.DataFrame({"2330": [9.9]}), path)   # 右界之前的舊 cache：沒有 end 鍵
        got = s3.cached_panel(path, build, engine_fn, "2026-10-02")
        check("cached_panel: 無 end 鍵的舊 cache → 重算，不當成命中",
              built[-1] == "2026-10-02" and float(got.iloc[0, 0]) == 1000.0)

        s3.cached_panel(None, build, engine_fn, "2026-10-02")
        check("cached_panel: 未給 cache 路徑 → 照常建立", built[-1] == "2026-10-02")

    # (7) `date_bound` 是 argparse 的 `type=`：驗證用 `exclusive_bound`，但交回 `end`
    # 本身（`exclusive_bound` 的回傳值是 end+1 天，直接拿去當 CLI 值會多一天）。
    check("date_bound: 合法日界原值交回（不是 end+1 天）",
          s3.date_bound("2026-09-08") == "2026-09-08")
    for bad in BAD_ENDS:
        try:
            s3.date_bound(bad)
            got = None
        except Exception as e:
            got = e
        # ArgumentTypeError 而非 ValueError：argparse 會丟掉 ValueError 的訊息，
        # 只印 "invalid date_bound value"，使用者看不到「右界只收日界」這句話。
        check(f"date_bound: {bad!r} → ArgumentTypeError 且保留原訊息",
              isinstance(got, argparse.ArgumentTypeError) and "bare date" in str(got),
              repr(got))

    # (8) 拒絕真的發生在 argparse 層。舊版 `--end` 沒有 `type=`，`ValueError` 要等
    # panel builder 組 SQL 才丟得出來——也就是 `load_panels()` 讀完 exec pkl／連上 DB
    # 之後。這裡以 stdout 全空證明：四支的第一個 print 都在 load 之後或之中。
    for script in ("s1_pool_intersection", "s2_reconcile_claim",
                   "s3_displacement", "s7_turnover_ground_truth"):
        r = subprocess.run([sys.executable, os.path.join(HERE, f"{script}.py"),
                            "--end", "2026-09-08 11:30"],
                           capture_output=True, text=True, timeout=300)
        check(f"{script}: --end 帶時間 → argparse 層即退出（rc=2）", r.returncode == 2,
              f"rc={r.returncode} stderr={r.stderr[-300:]}")
        check(f"{script}: 退出前沒有載入任何 panel（stdout 全空）", r.stdout == "",
              repr(r.stdout[:300]))
        check(f"{script}: 錯誤訊息說明右界只收日界", "bare date" in r.stderr,
              r.stderr[-300:])

    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILED: {FAILURES}'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
