"""wf1_p3_r2_attribution 的合成資料測試（HH-740）。

**只用合成資料**：植入已知的 Γ／I，驗證 PASS／FAIL／inconclusive、守門、順延與無狀態判定。
dev 與凍結窗上不回放（HH-460 §6）。

執行：uv run --with pytest pytest autoresearch/well_frozen1/tools/test_wf1_p3_r2_attribution.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wf1_p3_r2_attribution as A

PHASE = {"avaxusdt": 4, "solusdt": 4, "adausdt": 16, "bnbusdt": 16,
         "dogeusdt": 20, "ethusdt": 20, "trxusdt": 20, "xrpusdt": 20}
COST = 2e-4


def synth_ledger(seed: int, events_per_month: float, cell_mean: dict[str, float],
                 sd: float = 0.02, frac_big: float = 0.5, end: str = "2028-04-12"):
    """合成的已結算段帳本＋BTC 4h 收盤。

    事件段的 `u` 由各格的植入均值 `cell_mean[格]` 加噪音決定；事件後那一段空手付出場成本
    （歸回事件，測 design_killrule §1 的歸集）。BTC 收盤的 `r_btc` 在事件時點被改寫成
    指定的大／小、上／下。
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(A.FROZEN_ON, pd.Timestamp(end, tz="UTC"), freq="1D")
    pooled = sorted({d + pd.Timedelta(hours=h) for d in days for h in set(PHASE.values())})
    p = events_per_month / (30.44 * 3)
    is_ev = rng.random(len(pooled)) < p
    for i in np.flatnonzero(is_ev):           # 事件間至少隔一天，讓出場段乾淨地落在空手段
        if i + 1 < len(pooled) and is_ev[i]:
            is_ev[i + 1:i + 3] = False
    grid = pd.date_range(A.FROZEN_ON - pd.Timedelta(days=2), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1), freq="4h")
    r = pd.Series(rng.normal(0, 0.004, len(grid)), index=grid)
    info = {}
    for t in np.asarray(pooled)[is_ev]:
        big, up = rng.random() < frac_big, rng.random() < 0.5
        mag = rng.uniform(0.03, 0.08) if big else rng.uniform(0.012, 0.025)
        r[t] = mag if up else -mag
        info[t] = f"{'big' if big else 'small'}_{'up' if up else 'down'}"
    close = pd.Series(30000 * np.exp(r.cumsum().to_numpy()), index=grid)

    rows, held_prev = [], {}
    for t in pooled:
        u_t = info.get(t)
        mu = None if u_t is None else cell_mean[u_t] + rng.normal(0, sd)
        for sym, h in PHASE.items():
            if t.hour != h:
                continue
            w = 0.0 if mu is None else (1.0 if rng.random() < 0.5 else -1.0)
            prev = held_prev.get(sym, 0.0)
            net = (mu if mu is not None else 0.0) - abs(w - prev) * COST
            rows.append((sym, t, w, net))
            held_prev[sym] = w
    seg = pd.DataFrame(rows, columns=["symbol", "ts", "target_weight", "net"])
    return seg, close


ZERO = dict.fromkeys(A.CELLS, 0.0)


def plant(big=0.0, up=0.0, inter=0.0, base=0.002):
    """格均值：M 主效應 big、D 主效應 up、交互 inter。"""
    return {"big_up": base + big + up + inter, "big_down": base + big - up - inter,
            "small_up": base - big + up - inter, "small_down": base - big - up + inter}


# ── 1. 歸集與事件表 ────────────────────────────────────────────────────────────

def test_event_blocks_attributes_exit_cost_back_to_event():
    net = np.array([0.0, 0.01, -0.0002, 0.0, 0.02, -0.0002])
    ev = np.array([False, True, False, False, True, False])
    u = A.event_blocks(net, ev)
    assert np.allclose(u, [0.01 - 0.0002, 0.02 - 0.0002])


def test_event_table_window_cutoff_and_sum_identity():
    seg, close = synth_ledger(1, 10, plant())
    cut = A.READINGS["6m"]
    ev = A.event_table(seg, close, cut)
    s = seg.assign(ts=pd.to_datetime(seg["ts"], utc=True))
    s = s[(s.ts >= A.FROZEN_ON) & (s.ts + A.SETTLE_LAG <= cut)]
    pooled = s.groupby("ts")["net"].mean()
    first = ev["ts"].iloc[0]
    assert abs(ev["u"].sum() - pooled[pooled.index >= first].sum()) < 1e-12
    assert (ev["ts"] + A.SETTLE_LAG <= cut).all() and (ev["ts"] >= A.FROZEN_ON).all()
    # 出場成本確實留在 u 裡：u 比「只取持倉那一格」小（ForwardLedger event_net 的口徑）
    held_only = s[s.target_weight != 0].groupby("ts")["net"].mean()
    assert ev["u"].sum() < held_only[held_only.index >= first].sum()


def test_r_btc_labels_follow_planted_cells_and_cut():
    seg, close = synth_ledger(2, 10, plant())
    ev = A.event_table(seg, close, A.READINGS["18m"])
    assert ((np.abs(ev["r_btc"]) > A.M_CUT) == ev["big"]).all()
    assert ev["big"].mean() == pytest.approx(0.5, abs=0.1)


def test_missing_btc_bar_raises_not_dropped():
    seg, close = synth_ledger(3, 10, plant())
    ev = A.event_table(seg, close, A.READINGS["6m"])
    with pytest.raises(ValueError, match="缺 BTC"):
        A.event_table(seg, close.drop(ev["ts"].iloc[3] - A.BAR), A.READINGS["6m"])


# ── 2. 檢定：植入已知效應 ──────────────────────────────────────────────────────

def _ev(seed, cm, epm=12, reading="12m", **kw):
    seg, close = synth_ledger(seed, epm, cm, **kw)
    return A.event_table(seg, close, A.READINGS[reading])


def test_planted_gamma_positive_passes_and_unlocks_holm():
    out = A.primary_family(_ev(10, plant(big=0.012)))
    assert out["gamma"]["verdict"] == "PASS"
    assert out["delta_m"]["holm_reject"] is True
    assert out["delta_d"]["status"] in ("主張", "不顯著")


def test_planted_direction_wins_gives_fail():
    out = A.primary_family(_ev(11, plant(up=0.012)))
    assert out["gamma"]["verdict"] == "FAIL"
    assert out["delta_m"]["status"].startswith("描述性")


def test_signed_prediction_counts_negative_delta_d_as_support():
    # v2 維持有號：下殺明顯比上衝賺（Δ_D 很負）也推高 Γ
    out = A.primary_family(_ev(12, plant(up=-0.012)))
    assert out["gamma"]["obs"] > 0 and out["gamma"]["verdict"] == "PASS"


def test_null_gamma_false_pass_rate_near_alpha():
    passes = sum(A.primary_family(_ev(100 + s, plant(), epm=10))["gamma"]["verdict"] == "PASS"
                 for s in range(60))
    assert passes <= 8          # 期望 3／60；二項 P(X ≥ 9) < 0.01


def test_interaction_planted_passes_with_sign_and_null_is_inconclusive():
    hit = A.interaction_family(_ev(20, plant(inter=0.012), reading="18m"))
    assert hit["verdict"] == "PASS" and hit["sign"] == "+"
    neg = A.interaction_family(_ev(21, plant(inter=-0.012), reading="18m"))
    assert neg["verdict"] == "PASS" and neg["sign"] == "-"
    null = A.interaction_family(_ev(22, plant(), reading="18m"))
    assert null["verdict"] == "inconclusive"


def test_month_permutation_preserves_monthly_label_counts():
    ev = _ev(30, plant())
    lab, month = ev["big"].to_numpy(bool), ev["month"].to_numpy()
    perm = A.month_permutations(lab, month, seed=1, n_draw=50)
    for mth in set(month):
        idx = month == mth
        assert (perm[:, idx].sum(axis=1) == lab[idx].sum()).all()
    assert not (perm == lab).all(axis=1).all()


def test_seeds_make_results_reproducible():
    ev = _ev(31, plant(big=0.005))
    assert A.primary_family(ev) == A.primary_family(ev)


def test_holm_order():
    assert A.holm2({"a": 0.02, "b": 0.04}) == {"a": True, "b": True}
    assert A.holm2({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}
    assert A.holm2({"a": 0.01, "b": 0.06}) == {"a": True, "b": False}


# ── 3. 時點規則 ───────────────────────────────────────────────────────────────

def test_dense_events_adjudicate_primary_at_6m_then_descriptive():
    seg, close = synth_ledger(40, 20, plant(big=0.012))
    r6 = A.read(seg, close, "6m")
    assert r6["primary"]["status"] == "adjudicate"
    assert r6["primary"]["stats"]["gamma"]["verdict"] == "PASS"
    assert r6["interaction"]["status"] == "not_yet" and "stats" not in r6["interaction"]
    r12 = A.read(seg, close, "12m")
    assert r12["primary"]["status"] == "descriptive" and r12["primary"]["adjudicated_on"] == "6m"
    assert r12["primary"]["stats"]["note"] == "描述性・不主張"
    assert r12["primary"]["stats"]["gamma"]["verdict"] == "PASS（描述性）"
    assert all(r12["primary"]["stats"][k]["status"] == "描述性・不主張" for k in ("delta_m", "delta_d"))
    assert "主張）" not in A.to_markdown(r12).split("交互")[0].replace("不主張）", "")
    assert r12["interaction"]["status"] == "adjudicate"


def test_sparse_big_cell_defers_primary_to_12m():
    # 低波動期：大事件只佔 ~25%，6m 時「大」那格 < 20
    seg, close = synth_ledger(41, 8, plant(), frac_big=0.25)
    c6 = A.read(seg, close, "6m")["counts"]
    assert c6["big"] < A.MIN_CELL
    assert A.read(seg, close, "6m")["primary"]["status"] == "deferred"
    r12 = A.read(seg, close, "12m")
    assert r12["counts"]["big"] >= A.MIN_CELL and r12["primary"]["status"] == "adjudicate"


def test_never_enough_gives_final_inconclusive_at_18m():
    seg, close = synth_ledger(42, 6, plant(), frac_big=0.05)
    r18 = A.read(seg, close, "18m")
    assert r18["counts"]["big"] < A.MIN_CELL
    assert r18["primary"]["status"] == "final_insufficient"
    assert r18["primary"]["final_verdict"] == "inconclusive"
    assert r18["interaction"]["status"] == "final_insufficient"


def test_kill_date_freezes_sample_and_rule_still_applies():
    seg, close = synth_ledger(43, 20, plant())
    kill = pd.Timestamp("2026-12-01", tz="UTC")
    r12 = A.read(seg, close, "12m", kill_date=kill)
    assert r12["cutoff"] == str(kill)
    ev = A.event_table(seg, close, kill)
    assert r12["n_events"] == len(ev)
    assert r12["primary"]["status"] in ("deferred", "adjudicate")


def test_insufficient_cells_still_print_descriptive_when_possible():
    seg, close = synth_ledger(44, 8, plant(), frac_big=0.25)
    r6 = A.read(seg, close, "6m")
    assert r6["primary"]["status"] == "deferred"
    assert r6["primary"]["stats"]["note"] == "描述性・不主張"


def test_markdown_renders_every_status():
    seg, close = synth_ledger(45, 20, plant(big=0.012))
    for r in A.ORDER:
        md = A.to_markdown(A.read(seg, close, r))
        assert "主族" in md and "交互" in md
