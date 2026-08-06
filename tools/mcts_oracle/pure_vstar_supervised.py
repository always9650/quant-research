#!/usr/bin/env python
"""純監督 V* 蒸餾臂（reward_dist v2 追問實驗 Q2）。

total_loss = MSE(aux_head(共享特徵), V*_zscore) —— 無 PPO loss、無 env 互動。
架構與 c′ 完全同構（同 TransformerFeaturesExtractor + AuxValueHead、同 obs 管線、
同 v3_mtf cache、同 D60 train parquet V* label），唯一差異 = 目標函數。
訓練後在 valid 上以 argmax(V̂*) 當 target policy，供統一重放引擎比較。

執行（worktree root）：
  uv run python tools/mcts_oracle/pure_vstar_supervised.py \
    --config configs/btcusdt_1min_v3mtf_auxhead_target_state.yaml \
    --steps 8000 --batch 1024 --out-dir <dir> \
    --cli --ppo.learning_rate 0.0003 --ppo.clip_range 0.10 --ppo.vf_coef 0.3 \
          --network.transformer_dim_feedforward 256 --network.transformer_dropout_rate 0.2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

WIN = 20          # slide_window
POS_DIMS = 2      # [position_flag, unrealized_pnl_pct] — 監督探針固定 FLAT=0
SEED = 20260805


def build_env_inner(hp, data, config, which: str):
    from modules.make_env import make_env
    datas = data.train_datas if which == "train" else data.valid_datas
    npy = data.npy_train if which == "train" else data.npy_valid
    env = make_env(datas=datas, mode="eval", hp=hp, trainer=None,
                   config=config, npy_array=npy, symbols=data.symbols)()
    inner = env
    while hasattr(inner, "env"):
        inner = inner.env
    inner.reset(seed=0)
    return env, inner


def join_vstar(inner, parquets: list[Path]):
    """env bar ts → V*[3]（zscore 前的原值）；無 label 的 bar 回 NaN。

    v3 WF：接受多個 parquet（train+valid 聯集），concat 後 reindex——fold 的
    train/valid 區間可跨原始切分縫。best_target=-1 的列（原切分尾端 D 根無效）
    V 值一併設 NaN，自然剔除於訓練與讀數之外。
    """
    ts = pd.to_datetime(inner.current_data["Date"]).reset_index(drop=True)
    frames = []
    for pq in parquets:
        sig = pd.read_parquet(pq)
        valid = sig["best_target_flat"].to_numpy() >= 0
        frames.append(pd.DataFrame(
            {"V_short": np.where(valid, sig["V_short"], np.nan),
             "V_flat": np.where(valid, sig["V_flat"], np.nan),
             "V_long": np.where(valid, sig["V_long"], np.nan)},
            index=pd.to_datetime(sig["ts"]).to_numpy()))
    v = pd.concat(frames).sort_index()
    assert not v.index.duplicated().any(), "label parquet 聯集有重複 ts"
    out = v.reindex(ts.to_numpy()).to_numpy(np.float64)
    return ts, out


def batch_obs(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(B,) 索引 → (B, WIN, F+POS_DIMS) obs；position 維固定 0。"""
    B = len(idx)
    Fdim = arr.shape[1]
    out = np.zeros((B, WIN, Fdim + POS_DIMS), dtype=np.float32)
    for k, i in enumerate(idx):
        out[k, :, :Fdim] = arr[i - WIN + 1:i + 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cli", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters
    from modules.load_data import DataLoader
    from modules.train import _build_model

    sys.argv = ["sup", "--config", args.config] + list(args.cli)
    hp = Hyperparameters.from_args(parse_args())
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = DataLoader(hp).prepare_all_data(hp.symbols)
    with open("modules/Fit_Model.yaml") as f:
        fit_cfg = yaml.safe_load(f)
    config = next(item for item in fit_cfg["fit_model"] if item["Design_for"] == hp.fit_model)

    env_tr, inner_tr = build_env_inner(hp, data, config, "train")
    env_va, inner_va = build_env_inner(hp, data, config, "valid")

    sig_dir = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/oracle_signals"
    # v3 WF：train/valid parquet 聯集（fold 區間可跨原始切分縫；-1 無效列 → NaN 剔除）
    label_union = [sig_dir / "BTCUSDT_1min_D60_train.parquet",
                   sig_dir / "BTCUSDT_1min_D60_valid.parquet"]
    ts_tr, v_tr = join_vstar(inner_tr, label_union)
    ts_va, v_va = join_vstar(inner_va, label_union)

    arr_tr = np.asarray(inner_tr._data_array, dtype=np.float32)
    arr_va = np.asarray(inner_va._data_array, dtype=np.float32)
    ok_tr = np.isfinite(v_tr).all(axis=1)
    ok_tr[:WIN - 1] = False
    ok_va = np.isfinite(v_va).all(axis=1)
    ok_va[:WIN - 1] = False
    idx_tr = np.flatnonzero(ok_tr)
    idx_va = np.flatnonzero(ok_va)
    mu, sd = v_tr[ok_tr].mean(axis=0), v_tr[ok_tr].std(axis=0)
    y_tr = ((v_tr - mu) / sd).astype(np.float32)
    y_va = ((v_va - mu) / sd).astype(np.float32)
    print(f"[data] train bars={len(idx_tr):,}  valid bars={len(idx_va):,}  "
          f"F={arr_tr.shape[1]}  V* mu={mu.round(4)} sd={sd.round(4)}", flush=True)

    # 同構模型（aux head 附掛於 policy）；只用 features_extractor + aux_value_head
    model = _build_model(hp, env_tr, tensorboard_log=None, verbose=0)
    policy = model.policy
    head = policy.aux_value_head
    device = model.device
    params = list(policy.features_extractor.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    print(f"[model] device={device}  trainable={sum(p.numel() for p in params):,}", flush=True)

    # 固定 valid 讀數子樣本（速度）
    rng = np.random.default_rng(SEED)
    va_probe = rng.choice(idx_va, size=min(20000, len(idx_va)), replace=False)

    def forward(obs_np: np.ndarray) -> torch.Tensor:
        obs_t = torch.as_tensor(obs_np, device=device)
        feats = policy.extract_features(obs_t)
        if isinstance(feats, tuple):
            feats = feats[0]
        return head(feats)

    def evaluate(idx_probe: np.ndarray, arr, y, v_raw):
        policy.set_training_mode(False)
        preds = []
        with torch.no_grad():
            for s in range(0, len(idx_probe), 4096):
                chunk = idx_probe[s:s + 4096]
                preds.append(forward(batch_obs(arr, chunk)).cpu().numpy())
        pred = np.concatenate(preds)
        mse = float(((pred - y[idx_probe]) ** 2).mean())
        agree = float((pred.argmax(1) == v_raw[idx_probe].argmax(1)).mean())
        policy.set_training_mode(True)
        return mse, agree, pred

    # v3 WF：best-agree 早停點追蹤（probe agree 改善時快照權重；final 與 best 雙讀數）
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    best = {"step": 0, "agree": -1.0, "mse": np.inf, "state": None}

    def snapshot():
        return {
            "fe": {k: v.detach().cpu().clone()
                   for k, v in policy.features_extractor.state_dict().items()},
            "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        }

    t0 = time.time()
    policy.set_training_mode(True)
    for step in range(1, args.steps + 1):
        bi = rng.choice(idx_tr, size=args.batch)
        pred = forward(batch_obs(arr_tr, bi))
        loss = F.mse_loss(pred, torch.as_tensor(y_tr[bi], device=device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        if step % 500 == 0 or step == 1:
            v_mse, v_agree, _ = evaluate(va_probe, arr_va, y_va, v_va)
            curve_rows.append({"step": step, "train_mse": loss.item(),
                               "valid_mse_probe": v_mse, "valid_agree_probe": v_agree})
            if v_agree > best["agree"]:
                best.update(step=step, agree=v_agree, mse=v_mse, state=snapshot())
            print(f"[{step:5d}] train_mse={loss.item():.4f}  valid_mse={v_mse:.4f}  "
                  f"valid_argmax_agree={v_agree:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(curve_rows).to_csv(out_dir / "vstar_supervised_curve.tsv",
                                    sep="\t", index=False)

    # ── 全 valid 推論 → argmax target 序列（final 與 best-agree 雙 dump）──────
    def full_valid_dump(tag: str):
        policy.set_training_mode(False)
        preds = []
        with torch.no_grad():
            for s in range(0, len(idx_va), 4096):
                chunk = idx_va[s:s + 4096]
                preds.append(forward(batch_obs(arr_va, chunk)).cpu().numpy())
        pred_va = np.concatenate(preds)
        tg = pred_va.argmax(1) - 1
        df = pd.DataFrame({"ts": ts_va.iloc[idx_va].to_numpy(), "target": tg,
                           "vhat_short": pred_va[:, 0], "vhat_flat": pred_va[:, 1],
                           "vhat_long": pred_va[:, 2]})
        df.to_csv(out_dir / f"vstar_supervised_valid_targets_{tag}.tsv",
                  sep="\t", index=False)
        torch.save({"features_extractor": policy.features_extractor.state_dict(),
                    "aux_value_head": head.state_dict(), "mu": mu, "sd": sd},
                   out_dir / f"vstar_supervised_ckpt_{tag}.pt")
        m_full = float(((pred_va - y_va[idx_va]) ** 2).mean())
        a_full = float((pred_va.argmax(1) == v_va[idx_va].argmax(1)).mean())
        dist = np.bincount(tg + 1, minlength=3) / len(tg)
        print(f"[{tag}] valid_mse={m_full:.4f}  argmax_agree={a_full:.4f}  "
              f"target dist SHORT/FLAT/LONG={dist.round(4)}", flush=True)

    full_valid_dump("final")
    if best["state"] is not None:
        policy.features_extractor.load_state_dict(best["state"]["fe"])
        head.load_state_dict(best["state"]["head"])
        print(f"[bestagree] step={best['step']}  probe_agree={best['agree']:.4f}  "
              f"probe_mse={best['mse']:.4f}", flush=True)
        full_valid_dump("bestagree")


if __name__ == "__main__":
    main()
