"""well_frozen1 補格 P3 — R2 前向事件歸因：方向 vs 漲跌幅（HH-740，卡 HH-460 v2）。

為什麼：R2 的哪類事件賺錢，決定 v2 的閘門要不要依漲跌幅或依方向設條件。凍結預測（使用者先驗）
是有號的 `Γ = Δ_M − Δ_D > 0`。這是**歸因**，結果不得改 R2 v1 的 criteria／kill／倉位。

**規則在 `../design_r2_attribution.md` 已凍結（commit 1360bb3 / f72f331，早於本檔）**，本檔只執行它。
腳本沒有可調參數；只在 6m 2027-04-09／12m 2027-10-09／18m 2028-04-09 這三個讀取日各跑一次。
**dev 與凍結窗上一律不跑**（HH-460 §6：不得先看 dev 上哪種切法較好）；現在只用合成資料測試
（`test_wf1_p3_r2_attribution.py`）。

輸入（讀取日由執行者從 ForwardLedger 匯出，本檔不碰 DB）：
- `--segments`：`r2_conviction` v1 的已結算段，欄位 `symbol, ts, target_weight, net`
  （`settlement.settle_segments` 的輸出，含 `target_weight = 0` 的空手段）。例：
  `ReadingSeries(conn, specs)._settle(spec, reading_day).segments.to_csv(..., index=False)`
- `--btc-close`：BTC 的 4h 收盤，欄位 `ts, close`，左閉左標。例：
  `r2_conviction.recipe.decision_bars(btcusdt 1min bars)[["ts", "close"]].to_csv(..., index=False)`
（本 repo 的環境沒有 parquet 引擎；要用 `.parquet` 輸入須 `uv run --with pyarrow`）

執行：uv run python autoresearch/well_frozen1/tools/wf1_p3_r2_attribution.py \\
        --segments seg.csv --btc-close btc.csv --reading 6m [--kill-date YYYY-MM-DD] --out-dir DIR
輸出：DIR/wf1_p3_r2_attribution_<reading>.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# ── design_r2_attribution.md 的凍結常數（不是可調參數）──────────────────────────
FROZEN_ON = pd.Timestamp("2026-10-09", tz="UTC")
READINGS = {"6m": pd.Timestamp("2027-04-09", tz="UTC"),
            "12m": pd.Timestamp("2027-10-09", tz="UTC"),
            "18m": pd.Timestamp("2028-04-09", tz="UTC")}
ORDER = ["6m", "12m", "18m"]
I_FIRST = "12m"                     # §4：2×2 交互最早在 12m 讀
SETTLE_LAG = pd.Timedelta(hours=28)  # 決策棒收盤 +4h、出場棒收盤 +28h（settlement.SETTLEMENT_LAG）
BAR = pd.Timedelta(hours=4)
M_CUT = 0.026976                    # HH-460 §2：dev pooled 655 事件段的 |r_btc| 中位數
E_YR = 89.8                         # recipe 常數，所有格共用
MIN_CELL = 20
N_DRAW = 2000
SEED_DM, SEED_DD, SEED_G, SEED_I = 20261012, 20261013, 20261014, 20261015
ALPHA = 0.05
CELLS = ["big_up", "big_down", "small_up", "small_down"]   # bootstrap 的分層與 rng 消耗順序


# ── 1. 帳本 → 事件表 ───────────────────────────────────────────────────────────

def cutoff_for(reading: str, kill_date: pd.Timestamp | None) -> pd.Timestamp:
    day = READINGS[reading]
    return day if kill_date is None else min(day, kill_date)


def event_blocks(net: np.ndarray, is_event: np.ndarray) -> np.ndarray:
    """事件段報酬 u_j（design_killrule.md §1；`wf1_p1_killrule.event_blocks` 同式）。

    每段的 net 歸給「≤ 它的最後一個事件段」後加總，事件後空手段的出場成本因此歸回該事件。
    """
    ev = np.flatnonzero(is_event)
    if len(ev) == 0:
        return np.zeros(0)
    grp = np.searchsorted(ev, np.arange(len(net)), side="right") - 1
    m = grp >= 0
    assert int(m.sum()) == len(net) - int(ev[0]), "歸集沒有覆蓋第一個事件之後的每一段"
    u = np.bincount(grp[m], weights=np.nan_to_num(net[m]), minlength=len(ev))
    assert abs(u.sum() - np.nansum(net[m])) < 1e-9, "Σu ≠ Σnet"
    return u


def event_table(segments: pd.DataFrame, btc_close: pd.Series,
                cutoff: pd.Timestamp) -> pd.DataFrame:
    """窗 `[FROZEN_ON, cutoff)` 內已結算的事件段：`ts, u, r_btc, big, up, month`。"""
    seg = segments.loc[:, ["symbol", "ts", "target_weight", "net"]].copy()
    seg["ts"] = pd.to_datetime(seg["ts"], utc=True)
    seg = seg[(seg["ts"] >= FROZEN_ON) & (seg["ts"] + SETTLE_LAG <= cutoff)]
    cols = ["ts", "u", "r_btc", "big", "up", "month"]
    if seg.empty:
        return pd.DataFrame(columns=cols)
    pooled = seg.groupby("ts").agg(net=("net", "mean"),
                                   held=("target_weight", lambda w: bool((w != 0).any())))
    pooled = pooled.sort_index()
    is_ev = pooled["held"].to_numpy()
    if not is_ev.any():
        return pd.DataFrame(columns=cols)
    u = event_blocks(pooled["net"].to_numpy(dtype=float), is_ev)
    ts = pooled.index[is_ev]

    close = btc_close.copy()
    close.index = pd.to_datetime(close.index, utc=True)
    c_now, c_prev = close.reindex(ts).to_numpy(), close.reindex(ts - BAR).to_numpy()
    bad = np.isnan(c_now) | np.isnan(c_prev)
    if bad.any():
        raise ValueError(f"事件段 {list(ts[bad][:5])} 缺 BTC 決策棒或前一根 4h 收盤；"
                         "r_btc 不靜默剔除（design §6-4）")
    r = np.log(c_now) - np.log(c_prev)
    return pd.DataFrame({"ts": ts, "u": u, "r_btc": r, "big": np.abs(r) > M_CUT,
                         "up": r > 0, "month": ts.strftime("%Y-%m")})


def cell_counts(ev: pd.DataFrame) -> dict[str, int]:
    big, up = ev["big"].to_numpy(bool), ev["up"].to_numpy(bool)
    return {"big": int(big.sum()), "small": int((~big).sum()),
            "up": int(up.sum()), "down": int((~up).sum()),
            "big_up": int((big & up).sum()), "big_down": int((big & ~up).sum()),
            "small_up": int((~big & up).sum()), "small_down": int((~big & ~up).sum())}


PRIMARY_CELLS = ["big", "small", "up", "down"]   # design §6-8：兩組二分的四格


def ready(counts: dict[str, int], family: str, floor: int = MIN_CELL) -> bool:
    keys = PRIMARY_CELLS if family == "primary" else CELLS
    return all(counts[k] >= floor for k in keys)


# ── 2. 統計量 ─────────────────────────────────────────────────────────────────

def sharpe_rows(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """逐列 Sharpe（ddof=1、√E_YR）。`mask` 選出每列要納入的元素；n < 2 或 sd ≈ 0 → nan。"""
    x = np.atleast_2d(x)
    m = np.ones_like(x, dtype=bool) if mask is None else np.atleast_2d(mask)
    n = m.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(m, x, 0.0).sum(axis=1) / n
        var = np.where(m, (x - mu[:, None]) ** 2, 0.0).sum(axis=1) / (n - 1)
        sd = np.sqrt(var)
        out = mu / sd * np.sqrt(E_YR)
    return np.where((n >= 2) & (sd > 1e-12), out, np.nan)


def diff_sharpe(u: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """S(lab) − S(~lab)，lab 可為 (n,) 或 (B, n)。"""
    lab = np.atleast_2d(lab)
    uu = np.broadcast_to(u, lab.shape)
    return sharpe_rows(uu, lab) - sharpe_rows(uu, ~lab)


def month_permutations(lab: np.ndarray, month: np.ndarray, seed: int,
                       n_draw: int = N_DRAW) -> np.ndarray:
    """按月分層的標籤置換（design §6-6）：每個日曆月內各自打亂，回傳 (n_draw, n)。"""
    rng = np.random.default_rng(seed)
    out = np.empty((n_draw, len(lab)), dtype=bool)
    for mth in sorted(set(month)):
        idx = np.flatnonzero(month == mth)
        order = np.argsort(rng.random((n_draw, len(idx))), axis=1)
        out[:, idx] = lab[idx][order]
    return out


def perm_test(u: np.ndarray, lab: np.ndarray, month: np.ndarray, seed: int) -> dict:
    obs = float(diff_sharpe(u, lab)[0])
    null = diff_sharpe(u, month_permutations(lab, month, seed))
    ok = np.isfinite(null)
    p = (1 + int((np.abs(null[ok]) >= abs(obs)).sum())) / (int(ok.sum()) + 1)
    return {"obs": obs, "p_two_sided": float(p), "draws_dropped": int((~ok).sum())}


def cell_bootstrap(ev: pd.DataFrame, seed: int, n_draw: int = N_DRAW) -> dict[str, np.ndarray]:
    """四格分層 bootstrap：每格有放回地重抽同樣個數，回傳 {格: (n_draw, n_格)}。"""
    rng = np.random.default_rng(seed)
    big, up, u = ev["big"].to_numpy(bool), ev["up"].to_numpy(bool), ev["u"].to_numpy(float)
    masks = {"big_up": big & up, "big_down": big & ~up,
             "small_up": ~big & up, "small_down": ~big & ~up}
    out = {}
    for c in CELLS:
        uc = u[masks[c]]
        out[c] = uc[rng.integers(0, len(uc), (n_draw, len(uc)))] if len(uc) else np.zeros((n_draw, 0))
    return out


def _groups(cells: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def h(a: str, b: str) -> np.ndarray:
        return np.concatenate([cells[a], cells[b]], axis=1)

    return {"big": h("big_up", "big_down"), "small": h("small_up", "small_down"),
            "up": h("big_up", "small_up"), "down": h("big_down", "small_down")}


def gamma_of(cells: dict[str, np.ndarray]) -> np.ndarray:
    g = {k: sharpe_rows(v) for k, v in _groups(cells).items()}
    return (g["big"] - g["small"]) - (g["up"] - g["down"])


def interaction_of(cells: dict[str, np.ndarray]) -> np.ndarray:
    s = {k: sharpe_rows(v) for k, v in cells.items()}
    return s["big_up"] - s["big_down"] - s["small_up"] + s["small_down"]


def _observed_cells(ev: pd.DataFrame) -> dict[str, np.ndarray]:
    big, up, u = ev["big"].to_numpy(bool), ev["up"].to_numpy(bool), ev["u"].to_numpy(float)
    masks = {"big_up": big & up, "big_down": big & ~up,
             "small_up": ~big & up, "small_down": ~big & ~up}
    return {c: u[masks[c]][None, :] for c in CELLS}


def holm2(p: dict[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    """兩個假設的 Holm：p 較小者比 α/2，通過才讓另一個比 α。"""
    (k1, p1), (k2, p2) = sorted(p.items(), key=lambda kv: kv[1])
    r1 = p1 <= alpha / 2
    return {k1: r1, k2: bool(r1 and p2 <= alpha)}


def primary_family(ev: pd.DataFrame) -> dict:
    """主族：Γ（單尾，守門）→ 次要族 {Δ_M, Δ_D}（Holm）。回傳數字與「若裁決」的判定。"""
    u, month = ev["u"].to_numpy(float), ev["month"].to_numpy()
    dm = perm_test(u, ev["big"].to_numpy(bool), month, SEED_DM)
    dd = perm_test(u, ev["up"].to_numpy(bool), month, SEED_DD)
    g_obs = float(gamma_of(_observed_cells(ev))[0])
    draws = gamma_of(cell_bootstrap(ev, SEED_G))
    ok = np.isfinite(draws)
    lo, hi = (float(np.quantile(draws[ok], q)) for q in (0.05, 0.95))
    gamma_verdict = "PASS" if lo > 0 else "FAIL" if hi < 0 else "inconclusive"
    out = {"gamma": {"obs": g_obs, "lower_1s95": lo, "upper_1s95": hi,
                     "draws_dropped": int((~ok).sum()), "verdict": gamma_verdict},
           "delta_m": dm, "delta_d": dd}
    if gamma_verdict == "PASS":
        rej = holm2({"delta_m": dm["p_two_sided"], "delta_d": dd["p_two_sided"]})
        for k in ("delta_m", "delta_d"):
            out[k]["holm_reject"] = rej[k]
            out[k]["status"] = "主張" if rej[k] else "不顯著"
    else:
        for k in ("delta_m", "delta_d"):
            out[k]["status"] = "描述性・不主張（Γ 未 PASS）"
    return out


def interaction_family(ev: pd.DataFrame) -> dict:
    i_obs = float(interaction_of(_observed_cells(ev))[0])
    draws = interaction_of(cell_bootstrap(ev, SEED_I))
    ok = np.isfinite(draws)
    lo, hi = (float(np.quantile(draws[ok], q)) for q in (0.025, 0.975))
    verdict = "PASS" if (lo > 0 or hi < 0) else "inconclusive"
    return {"obs": i_obs, "ci95": [lo, hi], "draws_dropped": int((~ok).sum()),
            "verdict": verdict, "sign": ("+" if lo > 0 else "-") if verdict == "PASS" else None}


# ── 3. 時點規則（design §4、§6-10）─────────────────────────────────────────────

def family_status(segments: pd.DataFrame, btc_close: pd.Series, reading: str,
                  family: str, kill_date: pd.Timestamp | None) -> tuple[str, str | None]:
    """回傳 (狀態, 裁決日)。狀態 ∈ adjudicate / descriptive / deferred / final_insufficient / not_yet。

    以前幾個讀取日為 cutoff 重算段數（帳本只追加），無狀態地判斷是否已在更早裁決過。
    """
    first = ORDER.index(I_FIRST) if family == "interaction" else 0
    k = ORDER.index(reading)
    if k < first:
        return "not_yet", None
    for r in ORDER[first:k]:
        if ready(cell_counts(event_table(segments, btc_close, cutoff_for(r, kill_date))), family):
            return "descriptive", r
    counts = cell_counts(event_table(segments, btc_close, cutoff_for(reading, kill_date)))
    if ready(counts, family):
        return "adjudicate", reading
    return ("final_insufficient" if reading == ORDER[-1] else "deferred"), None


def _mark_descriptive(stats: dict, family: str) -> None:
    """未在本讀取日裁決的族：數字照印，但任何判定字樣都加上「描述性」，不留「主張」。"""
    stats["note"] = "描述性・不主張"
    if family == "primary":
        stats["gamma"]["verdict"] += "（描述性）"
        for k in ("delta_m", "delta_d"):
            stats[k]["status"] = "描述性・不主張"
            stats[k].pop("holm_reject", None)
    else:
        stats["verdict"] += "（描述性）"


def read(segments: pd.DataFrame, btc_close: pd.Series, reading: str,
         kill_date: pd.Timestamp | None = None) -> dict:
    """一個讀取日的完整歸因讀數。"""
    cutoff = cutoff_for(reading, kill_date)
    ev = event_table(segments, btc_close, cutoff)
    counts = cell_counts(ev)
    res = {"reading": reading, "reading_day": str(READINGS[reading].date()),
           "cutoff": str(cutoff), "kill_date": None if kill_date is None else str(kill_date),
           "n_events": len(ev), "counts": counts,
           "u_sum": float(ev["u"].sum()) if len(ev) else 0.0}
    for fam, fn in (("primary", primary_family), ("interaction", interaction_family)):
        status, when = family_status(segments, btc_close, reading, fam, kill_date)
        block: dict = {"status": status, "adjudicated_on": when}
        if status == "final_insufficient":
            block["final_verdict"] = "inconclusive"
        if status != "not_yet" and ready(counts, fam, floor=2):
            block["stats"] = fn(ev)
            if status != "adjudicate":
                _mark_descriptive(block["stats"], fam)
        res[fam] = block
    return res


# ── 4. 輸出 ───────────────────────────────────────────────────────────────────

STATUS_ZH = {"adjudicate": "本讀取日裁決", "descriptive": "已於 {when} 裁決，此處僅描述",
             "deferred": "段數不足，順延", "final_insufficient": "18m 仍段數不足 ⇒ 最終 inconclusive",
             "not_yet": "未到最早可讀日（12m）"}


def to_markdown(res: dict) -> str:
    c = res["counts"]
    lines = [f"## R2 事件歸因 {res['reading']}（{res['reading_day']}，cutoff {res['cutoff']}）", "",
             f"事件段 {res['n_events']}，Σu = {res['u_sum']:.5f}", "",
             "| 大 | 小 | 上衝 | 下殺 | 大上 | 大下 | 小上 | 小下 |", "|---|---|---|---|---|---|---|---|",
             "| " + " | ".join(str(c[k]) for k in PRIMARY_CELLS + CELLS) + " |", ""]
    for fam, title in (("primary", "主族 Γ = Δ_M − Δ_D（凍結預測 > 0）"), ("interaction", "2×2 交互 I")):
        b = res[fam]
        lines.append(f"### {title}：{STATUS_ZH[b['status']].format(when=b['adjudicated_on'])}")
        s = b.get("stats")
        if s and fam == "primary":
            g = s["gamma"]
            lines += [(f"- Γ = {g['obs']:+.3f}，單尾 95% [{g['lower_1s95']:+.3f}, {g['upper_1s95']:+.3f}]"
                       f" → {g['verdict']}"),
                      *(f"- {k} = {s[k]['obs']:+.3f}，p = {s[k]['p_two_sided']:.4f}（{s[k]['status']}）"
                        for k in ("delta_m", "delta_d"))]
        elif s:
            lines.append(f"- I = {s['obs']:+.3f}，95% [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]"
                         f" → {s['verdict']}{'（' + s['sign'] + '）' if s['sign'] else ''}")
        if s and "note" in s:
            lines.append(f"- {s['note']}")
        lines.append("")
    lines.append("誠實邊界：bootstrap 把事件當成彼此獨立，波動叢聚會讓區間偏窄（方向對凍結預測有利）。")
    return "\n".join(lines) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(here: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(here.parent), *args],
                          capture_output=True, text=True, check=False).stdout.strip()


def _load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--btc-close", type=Path, required=True)
    ap.add_argument("--reading", choices=ORDER, required=True)
    ap.add_argument("--kill-date", default=None, help="R2 被 kill 的時點（ISO；只填日期 = 00:00 UTC）")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if pd.Timestamp.now(tz="UTC") < READINGS[a.reading]:   # §4：讀取日前不得提早跑（防偷看）
        raise SystemExit(f"{a.reading} 讀取日 {READINGS[a.reading].date()} 未到，不得提早讀")

    kill = None if a.kill_date is None else pd.Timestamp(a.kill_date, tz="UTC")
    btc = _load(a.btc_close)
    btc_close = pd.Series(btc["close"].to_numpy(float), index=pd.to_datetime(btc["ts"], utc=True))
    res = read(_load(a.segments), btc_close, a.reading, kill)
    here = Path(__file__).resolve()
    res["provenance"] = {
        "segments_sha256": _sha256(a.segments), "btc_close_sha256": _sha256(a.btc_close),
        "script_commit": _git(here, "log", "-1", "--format=%H", "--", here.name),
        "script_dirty": bool(_git(here, "status", "--porcelain", "--", here.name)),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.out_dir / f"wf1_p3_r2_attribution_{a.reading}"
    stem.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    stem.with_suffix(".md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
