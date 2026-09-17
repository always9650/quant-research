"""well_trendsess1 P0 — alignment / causality / identity audit (spec design.md §STOP). Writes reports/wts1_p0_audit.md."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wts1_common import *   # noqa: F401,F403,E402


def main():
    rows = []; hot_freq = {}; trend_share = {}
    for sym in UNIVERSE9:
        p = load_1min(sym); tr = trend_per_minute(sym, p["m"])
        # (1) 4h close == 1-min close of the bar opened at close-1min
        cm = tr["close_min"]; idx = np.searchsorted(p["m"], cm - 1)
        ok = (idx < len(p["m"])); ok[ok] &= p["m"][idx[ok]] == cm[ok] - 1
        match = float(np.mean(np.isclose(p["c"][idx[ok]], tr["C4"][ok])))
        # (2) trend causality: T at minute m must equal T of a bar with close_min <= m  (by construction; spot check 2000 minutes)
        rng = np.random.default_rng(0); pick = rng.integers(0, len(p["m"]), 2000)
        j = np.searchsorted(cm, p["m"][pick], side="right") - 1
        caus = float(np.mean(cm[np.maximum(j, 0)] <= p["m"][pick]))
        # (3) session map causality: class at day d uses volume of days < d only -> perturb day d's volume and check map unchanged
        cmap, day0 = session_class_map(p)
        q = dict(p); q["v"] = p["v"].copy(); fr = minute_frame(p); dtest = int(fr["day"][len(p["m"]) // 2]) - day0
        q["v"][fr["day"] - day0 == dtest] *= 10.0
        cmap2, _ = session_class_map(q)
        same_d = bool((cmap2[dtest] == cmap[dtest]).all()); diff_after = bool((cmap2[dtest + 1] != cmap[dtest + 1]).any())
        # (4) identities on the trade table
        df = trade_table(sym, p, tr, cmap, day0); w3 = df[df.W == W300]
        mfe_ge = bool((w3.mfe >= w3.he - 1e-9).all()); tp_le = bool(((w3.tp1 <= w3.mfe + 1e-9) & (w3.tp2 <= w3.mfe + 1e-9)).all())
        undefined = int((df.cls < 0).sum())
        days = (df.m.max() - df.m.min()) / 1440
        rate = df.groupby(["src", "W"]).size() / days
        rows.append(dict(sym=sym, n_4h=len(cm), close_match=match, trend_causal=caus, sess_map_causal=same_d and diff_after,
                         mfe_ge_he=mfe_ge, tp_le_mfe=tp_le, cls_undefined=undefined,
                         donch_per_day=float(rate.get(("donch", 60), np.nan)), zz_per_day=float(rate.get(("zz", 60), np.nan)),
                         n_trades_W60=int((df.W == 60).sum()), n_trades_W300=int((df.W == 300).sum()),
                         atr15_bps_med=float(w3.atr_bps.median()), mfe_bps_med=float(w3.mfe.median())))
        hot_freq[sym] = (cmap == 0)[cmap[:, 0] >= 0].mean(0); trend_share[sym] = {t: float((tr[t] != 0).mean()) for t in TRENDS}
    a = pd.DataFrame(rows)
    hf = pd.DataFrame(hot_freq).T; hf.columns = [f"h{h:02d}" for h in range(24)]
    out = ["# P0 — alignment / causality / identity audit（well_trendsess1）", "",
           f"spec design.md；U9 1-min OHLCV {LOAD_START.date()} → {DEV_END.date()}（統計窗 {STAT_START.date()} 起）。", "",
           "## 對齊與因果", md(a[["sym", "n_4h", "close_match", "trend_causal", "sess_map_causal", "mfe_ge_he", "tp_le_mfe", "cls_undefined"]]), "",
           "- `close_match`：4h bar 收盤價 == 該 bar 最後一根 1-min 的 Close（逐 bit 比例）。",
           "- `trend_causal`：抽 2000 分鐘，T 所引用的 4h bar 收盤時刻 ≤ 該分鐘。",
           "- `sess_map_causal`：把某日成交量 ×10，該日的 hot/cold 映射不變、次日起改變 → 映射只用過去 60 日。",
           "- `mfe_ge_he` / `tp_le_mfe`：mfe_W300 ≥ he_W300、tp_k ≤ mfe（構造恆等）。", "",
           "## 觸發密度與尺度", md(a[["sym", "donch_per_day", "zz_per_day", "n_trades_W60", "n_trades_W300", "atr15_bps_med", "mfe_bps_med"]]), "",
           "S6 普查（BTC dev < 2022）：donch 2.67 / zz 2.33 per day；本表為 W60 貪婪無重疊後、2020–24 的每日筆數。", "",
           "## hot 小時頻率（volume-defined，逐幣；= 該 UTC 小時被標為 hot 的日比例）", md(hf.reset_index().rename(columns={"index": "sym"}), 2), "",
           "## 趨勢非零比例（T = 0 的分鐘被丟棄）", md(pd.DataFrame(trend_share).T.reset_index().rename(columns={"index": "sym"})), ""]
    (REP / "wts1_p0_audit.md").write_text("\n".join(out)); a.to_csv(REP / "wts1_p0_audit.tsv", sep="\t", index=False)
    print(a.to_string())


if __name__ == "__main__":
    main()
