#!/usr/bin/env python
"""Stage 2 工具鏈 smoke tests（純合成資料，不觸 Datas/；秒級）。

執行：uv run python tools/mcts_oracle/test_s2_smoke.py
（沿 test_dh_constrained_dp.py 的 plain-script check() 慣例，無 pytest 依賴）
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.params import Hyperparameters
from modules.feedback.raw_pnl_trade import RawPnlTradeFeedback
from modules.maskable_ppo_with_demo import DemoLoader, MaskablePPOWithDemo

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}  {detail}")


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


BARS = pd.date_range("2021-01-01", periods=8, freq="15min")


def _mk_sigma_parquet(dirpath: Path, sigma, sigma_bar=1.0) -> str:
    p = dirpath / "sigma.parquet"
    pd.DataFrame({
        "ts": BARS,
        "demo_action": np.full(len(BARS), -1, dtype=np.int8),
        "sigma_hat": np.asarray(sigma, dtype=np.float32),
        "sigma_bar": np.float32(sigma_bar),
    }).to_parquet(p, index=False)
    return str(p)


def _acct(prev_pos, cur_pos, pv, dt, complete):
    return {
        "previous_position": prev_pos, "current_position": cur_pos,
        "portfolio_history": list(pv), "current_dt": pd.Timestamp(dt),
        "is_complete_trade": complete, "initial_balance": 10000.0,
    }


def test_trade_settle():
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_trade"
    hp.feedback.enable_pnl_shaping = False
    fb = RawPnlTradeFeedback(hp)

    r, d = fb.calculate_reward(None, 2, _acct(0, 1, [10000, 9993], BARS[1], False))
    check("settle: 進場步不結算", r == 0.0 and "trade_settle" not in d)

    r, _ = fb.calculate_reward(None, 2, _acct(1, 1, [10000, 9993, 10050], BARS[2], False))
    check("settle: 持有步不結算", r == 0.0)

    r, d = fb.calculate_reward(None, 1, _acct(1, 0, [10000, 9993, 10050, 10093], BARS[3], True))
    check("settle: 平倉結算含進場費（baseline=進場前 PV）",
          approx(d.get("trade_settle", 0), 0.0093), f"got {d}")

    r, _ = fb.calculate_reward(None, 1, _acct(0, 0, [10000, 9993, 10050, 10093, 10093], BARS[4], False))
    check("settle: 平倉後 idle 無 reward", r == 0.0)


def test_flip_no_double_count():
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_trade"
    hp.feedback.enable_pnl_shaping = False
    fb = RawPnlTradeFeedback(hp)

    fb.calculate_reward(None, 2, _acct(0, 1, [10000, 9993], BARS[1], False))
    _, d1 = fb.calculate_reward(None, 0, _acct(1, -1, [10000, 9993, 10080], BARS[2], True))
    _, d2 = fb.calculate_reward(None, 1, _acct(-1, 0, [10000, 9993, 10080, 10030], BARS[3], True))
    check("flip: 前筆結算 = +0.0080", approx(d1["trade_settle"], 0.0080), f"got {d1}")
    check("flip: 後筆結算 = −0.0050", approx(d2["trade_settle"], -0.0050), f"got {d2}")
    check("flip: Σ settle = 總 PnL（每筆費用恰入一筆）",
          approx(d1["trade_settle"] + d2["trade_settle"], 0.0030))


def test_shaping():
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_trade"
    hp.feedback.enable_pnl_shaping = True
    hp.feedback.pnl_shaping_coef = 0.001
    hp.ppo.gamma = 0.99
    with tempfile.TemporaryDirectory() as td:
        sigma = [1.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        hp.feedback.pnl_shaping_sigma_path = _mk_sigma_parquet(Path(td), sigma, sigma_bar=2.0)
        fb = RawPnlTradeFeedback(hp)

        _, d = fb.calculate_reward(None, 1, _acct(0, 0, [10000, 10000], BARS[1], False))
        check("shaping: 閒置 = 0", approx(d["pnl_shaping"], 0.0))

        fb.reset()
        _, d = fb.calculate_reward(None, 2, _acct(0, 1, [10000, 9993], BARS[1], False))
        check("shaping: 進場 = c·γ·σ̂[t+1]/σ̄",
              approx(d["pnl_shaping"], 0.001 * 0.99 * (4.0 / 2.0)), f"got {d}")

        _, d = fb.calculate_reward(None, 2, _acct(1, 1, [10000, 9993, 10000], BARS[2], False))
        check("shaping: 持有 = c·(γ·Φ' − Φ)",
              approx(d["pnl_shaping"], 0.001 * (0.99 * 0.5 - 2.0)), f"got {d}")

        _, d = fb.calculate_reward(None, 1, _acct(1, 0, [10000, 9993, 10000, 10010], BARS[3], True))
        check("shaping: 出場 = −c·Φ", approx(d["pnl_shaping"], 0.001 * (-0.5)), f"got {d}")

    hp2 = Hyperparameters()
    hp2.feedback.feedback_type = "raw_pnl_trade"
    hp2.feedback.enable_pnl_shaping = True
    hp2.feedback.pnl_shaping_sigma_path = ""
    try:
        RawPnlTradeFeedback(hp2)
        check("shaping: 空 sigma_path raise", False)
    except ValueError:
        check("shaping: 空 sigma_path raise", True)


def test_demo_loader():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "demo.parquet"
        pd.DataFrame({
            "ts": BARS[:4],
            "demo_action": np.array([2, 2, -1, 0], dtype=np.int8),
        }).to_parquet(p, index=False)
        dl = DemoLoader(str(p))
        check("demo: exact match", dl.lookup(BARS[0]) == 2 and dl.lookup(BARS[3]) == 0)
        check("demo: sentinel -1", dl.lookup(BARS[2]) == -1)
        check("demo: 非 bar ts → -1", dl.lookup(BARS[0] + pd.Timedelta(minutes=1)) == -1)
        check("demo: 出界 → -1", dl.lookup(pd.Timestamp("2030-01-01")) == -1)


def test_anneal():
    m = object.__new__(MaskablePPOWithDemo)   # 不跑 __init__，只測純函式
    m._demo_p_start = 0.02
    m._demo_anneal_end = 1_500_000
    check("anneal: t=0 → p0", approx(m._demo_p_now(0), 0.02))
    check("anneal: t=50% → p0/2", approx(m._demo_p_now(750_000), 0.01))
    check("anneal: t=end → 0", m._demo_p_now(1_500_000) == 0.0)
    check("anneal: t>end → 0", m._demo_p_now(3_000_000) == 0.0)


def test_registry_and_params():
    from modules.feedback import make_expert_feedback
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_trade"
    hp.feedback.enable_pnl_shaping = False
    fb = make_expert_feedback(hp)
    check("registry: raw_pnl_trade 派發", isinstance(fb, RawPnlTradeFeedback))
    check("registry: reward_accumulates_pnl=True", fb.reward_accumulates_pnl is True)
    check("params: dqfd 欄位預設", hp.network.enable_dqfd_demo is False
          and hp.network.dqfd_force_window == 16
          and approx(hp.network.dqfd_p_start, 0.02)
          and hp.network.dqfd_anneal_end_steps == 1_500_000)


def main():
    for fn in (test_trade_settle, test_flip_no_double_count, test_shaping,
               test_demo_loader, test_anneal, test_registry_and_params):
        print(f"[{fn.__name__}]")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
