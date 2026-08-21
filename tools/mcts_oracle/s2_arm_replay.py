#!/usr/bin/env python
"""Stage 2 §9-7 — 裁決儀：checkpoint → fold valid 全段 rollout → 1min replay_1x + 全套 gate。

流程：
  1. 以 config yaml + wf_folds_15min.json 建 fold 的 valid env（15min v5 cache、
     mode=valid、full segment；reward/shaping 與判讀無關，replay 端一律關 shaping）。
  2. deterministic argmax rollout（masked；policy 本身即執行器）→ 每 step 記
     (bar Date, 執行後 position)。
  3. 映射 1min：step t 的倉位自 bar_close(t)=Date_t+15min 起生效至下一 step close
     → fold valid 1min universe 上的 target 序列 → `replay_1x`（taker 7 bps/side，
     Stage 1 同儀器）→ net bps/day + always-long + circular-shift null + 月度集中度。
  4. （robustness 欄）τ=0.6 遲滯執行器 rollout（modules/hysteresis.py 語義）同表並列。
  5. append 至 reports/stage2_results.tsv。

fold-win 判準（§9-7）：net > B2(fold) ∩ econ gate（net>0 ∩ trades≥50 ∩ p<0.05 ∩
conc<0.50）∩ net > always-long(fold)。B2 參考值由 dh_exec_probe.tsv 自動帶入。

執行（repo root）：
  uv run python tools/mcts_oracle/s2_arm_replay.py \
    --fold F3 --label G1_A1_F3_s42_best \
    --model-path saved_models/s2_g1_a1_f3/best_model.zip
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR, COST_PER_SIDE_TAKER, BARS_PER_DAY  # noqa: E402
from tools.mcts_oracle.dh_exec_probe import shift_null_p_exec  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402

FOLDS_15M = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "wf_folds_15min.json"
EXEC_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "dh_exec_probe.tsv"
OUT_TSV = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports" / "stage2_results.tsv"

MIN_TRADES = 50
GATE_P = 0.05
GATE_CONC = 0.50


def build_hp(config_path: str, fold: str, folds_json: str | None = None):
    """folds_json：fold split json 覆寫（Stage 4 p3 1MIN 用 wf_folds.json）；
    None = wf_folds_15min.json（原行為不變）。"""
    from modules.params import Hyperparameters
    hp = Hyperparameters()
    cfg = yaml.safe_load(Path(config_path).read_text())
    for section, kv in cfg.items():
        obj = getattr(hp, section)
        for k, v in kv.items():
            setattr(obj, k, v)
    folds_path = Path(folds_json) if folds_json else FOLDS_15M
    sp = json.loads(folds_path.read_text())["folds"][fold]
    hp.data.train_end_date = sp["train_end_date"]
    hp.data.train_valid_split_rate = sp["train_valid_split_rate"]
    # replay 端與 reward 無關：關 shaping / demo，避免外部檔案依賴
    hp.feedback.enable_pnl_shaping = False
    hp.network.enable_dqfd_demo = False
    hp.run.verbose = 0
    return hp, sp


def rollout(hp, mode_label: str, model, hyst_n: float = 0.0):
    """valid 全段 rollout → (dates, positions)；hyst_n>0 用遲滯執行器。"""
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    from modules.hysteresis import desired_action, resolve_mask_fallback

    data = DataLoader(hp).prepare_all_data(hp.symbols)
    assert data.valid_datas, "valid 資料為空"
    env = DummyVecEnv([make_env(
        datas=data.valid_datas, mode="valid", hp=hp, trainer=None,
        config={"drop_column": []},
    )])
    dates, poss = [], []
    obs = env.reset()
    dones = np.array([False])
    pos_sign = 0
    with torch.no_grad():
        while not dones[0]:
            mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
            if hyst_n > 0:
                obs_t, _ = model.policy.obs_to_tensor(obs)
                dist = model.policy.get_distribution(obs_t)
                dist.apply_masking(torch.as_tensor(mask[None, :]))
                p = dist.distributions[0].probs.detach().cpu().numpy()[0]
                a = resolve_mask_fallback(desired_action(p, pos_sign, hyst_n), mask, pos_sign)
                action = np.array([[a]])
            else:
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = np.asarray(action).reshape(1, -1)
            obs, _, dones, infos = env.step(action)
            info = infos[0]
            dates.append(info["Date"])
            poss.append(float(info["current_position"]))
            pos_sign = int(np.sign(poss[-1]))
    env.close()
    print(f"  [{mode_label}] rollout {len(dates)} steps", flush=True)
    return np.array(dates, dtype="datetime64[ns]"), np.array(poss)


def judge(fold: str, dates, poss, label: str, executor: str) -> dict:
    """15min 倉位 → 1min target → replay_1x + gates。"""
    ts_va, r_va = load_universe_ts(fold, SIGNALS_DIR, "valid")
    ts_ns = pd.to_datetime(ts_va).to_numpy().astype("datetime64[ns]").astype(np.int64)
    eff_from = (dates + np.timedelta64(15, "m")).astype(np.int64)   # bar close 起生效
    pos_sign = np.sign(poss)
    idx = np.searchsorted(eff_from, ts_ns, side="right") - 1
    t = np.where(idx >= 0, pos_sign[np.clip(idx, 0, None)], 0.0)

    n = len(r_va)
    n_days = n / BARS_PER_DAY
    rep = replay_1x(t, r_va, COST_PER_SIDE_TAKER)
    prev = np.concatenate([[0.0], t[:-1]])
    n_trades = int((np.abs(t - prev) > 0).sum())
    al_net = replay_1x(np.ones(n), r_va, COST_PER_SIDE_TAKER)["net"]

    # 月度集中度（正月份總和 share；沿 dh_exec_probe 語義）
    months = pd.to_datetime(ts_va).to_period("M").astype(str)
    step = rep["step"].copy()
    step[-1] -= abs(t[-1]) * COST_PER_SIDE_TAKER
    msum = pd.Series(step).groupby(pd.Series(months)).sum()
    total = float(msum.sum())
    conc = float(msum.max() / total) if total > 0 else float("nan")

    p = shift_null_p_exec(t, r_va, rep["net"]) \
        if rep["net"] > 0 and n_trades >= MIN_TRADES else float("nan")

    net_day = rep["net"] * 1e4 / n_days
    al_day = al_net * 1e4 / n_days
    econ_gate = bool(rep["net"] > 0 and n_trades >= MIN_TRADES and not np.isnan(p)
                     and p < GATE_P and not np.isnan(conc) and conc < GATE_CONC)

    # B2 參考（Stage 1 產物）
    b2_net = float("nan")
    if EXEC_TSV.exists():
        b2 = pd.read_csv(EXEC_TSV, sep="\t")
        row = b2[(b2["fold"] == fold) & (b2["delta"] == 15) & (b2["h"] == 15)
                 & (b2["tau"] == 0.6) & (b2["status"] == "ok")]
        if len(row):
            b2_net = float(row["net_bps_day"].iloc[0])

    fold_win = bool(econ_gate and net_day > b2_net and net_day > al_day)
    return {
        "label": label, "fold": fold, "executor": executor,
        "net_bps_day": net_day,
        "gross_bps_day": rep["gross"] * 1e4 / n_days,
        "always_long_bps_day": al_day,
        "b2_net_bps_day": b2_net,
        "n_trades": n_trades,
        "long_share": float((t > 0).mean()),
        "flat_share": float((t == 0).mean()),
        "max_month_share": conc,
        "shiftnull_p": p,
        "econ_gate": econ_gate,
        "fold_win": fold_win,
        "capture_ratio_pct": net_day / 1790.0 * 100.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_15min_s2.yaml")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--hysteresis", type=float, default=0.6,
                    help="robustness 欄的遲滯 n；0 = 略過")
    ap.add_argument("--out", default=str(OUT_TSV))
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO
    hp, _ = build_hp(args.config, args.fold)
    os.makedirs(hp.log_dir, exist_ok=True)
    model = MaskablePPO.load(args.model_path, device="auto")

    t0 = time.time()
    rows = []
    dates, poss = rollout(hp, "argmax", model, 0.0)
    rows.append(judge(args.fold, dates, poss, args.label, "argmax"))
    if args.hysteresis > 0:
        d2, p2 = rollout(hp, f"hyst{args.hysteresis}", model, args.hysteresis)
        rows.append(judge(args.fold, d2, p2, args.label, f"hyst{args.hysteresis}"))

    out = Path(args.out)
    df_new = pd.DataFrame(rows)
    df_new.insert(0, "model_path", args.model_path)
    if out.exists():
        df_all = pd.concat([pd.read_csv(out, sep="\t"), df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(out, sep="\t", index=False, float_format="%.6g")

    for r in rows:
        print(f"  {r['label']} [{r['executor']}]: net {r['net_bps_day']:+8.2f} "
              f"(B2 {r['b2_net_bps_day']:+7.2f} / AL {r['always_long_bps_day']:+7.2f}) "
              f"trades {r['n_trades']} p {r['shiftnull_p']} conc {r['max_month_share']:.2f} "
              f"gate {'PASS' if r['econ_gate'] else '-'} "
              f"{'** FOLD-WIN **' if r['fold_win'] else ''}", flush=True)
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
