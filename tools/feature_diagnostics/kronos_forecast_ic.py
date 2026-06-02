"""Kronos forecast-as-feature offline IC / oracle-MI gate.

Campaign: exp/btc1m-kronos_forecast (Path A — forecast-as-feature + offline cache).

Pipeline (lookahead-safe, rolling):
  At each anchor index i, feed Kronos the context window data[i-L+1 : i+1]
  (only bars up to and including i), autoregressively forecast pred_len bars
  ahead, then derive forecast features:
    pred_ret_h = log(pred_close_{t+h} / close_t)   for h in horizons
  and score them against the ACTUAL future log return at the same horizon via
  Spearman IC + histogram MI. A momentum null (past_ret_h) is scored too, so we
  can tell whether Kronos beats trivial trend-following.

This is a GATE before any RL: if Kronos forecast features carry no more signal
than momentum, swapping the v2 processor for Kronos is a structural NoGo
(cf. mcts_oracle closure: observation lacked signal, oracle-MI << 0.3).

Usage:
  uv run python tools/feature_diagnostics/kronos_forecast_ic.py \
    --kronos-model small --split test --n-anchors 1500 --batch-size 16

  # smoke (fast end-to-end validation):
  uv run python tools/feature_diagnostics/kronos_forecast_ic.py \
    --kronos-model mini --split test --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
VENDOR = os.path.join(os.path.dirname(__file__), "kronos_vendor")
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

from tools.feature_diagnostics._lib import (  # noqa: E402
    mutual_information,
    spearman_ic,
)

# ── Data contract (databackground.md) ────────────────────────────────────────
OHLCV_NPY = os.path.join(PROJECT_ROOT, "Datas", "BTCUSDT_1min_OHLCV.npy")
TRAIN_END = "2022-01-01"
TEST_START = "2022-01-01"
TRAIN_VALID_RATE = 0.7
HORIZONS = [1, 5, 30, 60, 240]

# ── Kronos model registry ────────────────────────────────────────────────────
KRONOS = {
    "mini": {
        "model": "NeoQuasar/Kronos-mini",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
        "max_context": 2048,
        "params": "4.1M",
    },
    "small": {
        "model": "NeoQuasar/Kronos-small",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "24.7M",
    },
    "base": {
        "model": "NeoQuasar/Kronos-base",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "102.3M",
    },
}


def load_ohlcv() -> pd.DataFrame:
    arr = np.load(OHLCV_NPY, allow_pickle=True)
    df = pd.DataFrame(
        arr, columns=["Date", "Open", "High", "Low", "Close", "Volume"]
    )
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def split_ohlcv(df: pd.DataFrame, split: str) -> pd.DataFrame:
    train_full = df[df["Date"] < TRAIN_END].reset_index(drop=True)
    n = len(train_full)
    cut = int(n * TRAIN_VALID_RATE)
    if split == "train":
        return train_full.iloc[:cut].reset_index(drop=True)
    if split == "validation":
        return train_full.iloc[cut:].reset_index(drop=True)
    if split == "test":
        return df[df["Date"] >= TEST_START].reset_index(drop=True)
    raise ValueError(f"unknown split {split}")


def build_predictor(model_size: str, context_len: int, device: str):
    from model import Kronos, KronosTokenizer, KronosPredictor

    spec = KRONOS[model_size]
    tok = KronosTokenizer.from_pretrained(spec["tokenizer"])
    mdl = Kronos.from_pretrained(spec["model"])
    mdl.eval()
    predictor = KronosPredictor(
        mdl, tok, device=device, max_context=context_len
    )
    return predictor


def make_anchors(n_rows: int, context_len: int, pred_len: int, n_anchors: int):
    """Evenly spaced anchor indices with full context + future available."""
    lo = context_len
    hi = n_rows - pred_len - 1
    if hi <= lo:
        raise ValueError("split too small for context+pred_len")
    n = min(n_anchors, hi - lo)
    return np.linspace(lo, hi, n).astype(int)


def run(
    model_size: str,
    split: str,
    context_len: int,
    pred_len: int,
    n_anchors: int,
    batch_size: int,
    sample_count: int,
    temperature: float,
    top_p: float,
    device: str,
) -> Dict:
    df = split_ohlcv(load_ohlcv(), split)
    close = df["Close"].values
    anchors = make_anchors(len(df), context_len, pred_len, n_anchors)
    # Kronos expects lowercase OHLCV column names
    price_cols = ["Open", "High", "Low", "Close", "Volume"]
    lower_map = {c: c.lower() for c in price_cols}

    predictor = build_predictor(model_size, context_len, device)

    pred_ret = {h: [] for h in HORIZONS}     # Kronos forecast feature
    act_ret = {h: [] for h in HORIZONS}      # actual future return (label)
    mom_ret = {h: [] for h in HORIZONS}      # momentum null (past return)

    t0 = time.time()
    n_batches = int(np.ceil(len(anchors) / batch_size))
    for b in range(n_batches):
        chunk = anchors[b * batch_size : (b + 1) * batch_size]
        df_list, xts_list, yts_list, anchor_close = [], [], [], []
        for i in chunk:
            ctx = df.iloc[i - context_len + 1 : i + 1]
            fut = df.iloc[i + 1 : i + 1 + pred_len]
            df_list.append(
                ctx[price_cols].rename(columns=lower_map).reset_index(drop=True)
            )
            xts_list.append(ctx["Date"].reset_index(drop=True))
            yts_list.append(fut["Date"].reset_index(drop=True))
            anchor_close.append(close[i])

        preds = predictor.predict_batch(
            df_list, xts_list, yts_list, pred_len=pred_len,
            T=temperature, top_p=top_p, sample_count=sample_count,
            verbose=False,
        )

        for k, i in enumerate(chunk):
            c0 = anchor_close[k]
            pclose = preds[k]["close"].values
            for h in HORIZONS:
                # Kronos forecast feature: predicted log-return to t+h
                pred_ret[h].append(np.log(max(pclose[h - 1], 1e-9) / c0))
                # actual label
                act_ret[h].append(np.log(close[i + h] / c0))
                # momentum null: realized past return over h bars
                mom_ret[h].append(np.log(c0 / close[i - h]))

        if b % 10 == 0 or b == n_batches - 1:
            el = time.time() - t0
            done = min((b + 1) * batch_size, len(anchors))
            print(
                f"[{model_size}/{split}] batch {b+1}/{n_batches} "
                f"({done}/{len(anchors)} anchors) {el:.0f}s",
                flush=True,
            )

    # ── Score ────────────────────────────────────────────────────────────────
    rows = []
    for h in HORIZONS:
        pr = pd.Series(pred_ret[h])
        ar = pd.Series(act_ret[h])
        mr = pd.Series(mom_ret[h])
        ic_kronos = spearman_ic(pr, ar)
        ic_mom = spearman_ic(mr, ar)
        # bins=10 → 100 cells; with n~1500 keeps finite-sample MI bias modest.
        # mi_edge subtracts the momentum-null MI so residual bias cancels.
        mi_kronos = mutual_information(pr.values, ar.values, bins=10)
        mi_mom = mutual_information(mr.values, ar.values, bins=10)
        # directional hit rate (sign agreement), Kronos
        valid = pr.notna() & ar.notna()
        hit = float(
            (np.sign(pr[valid]) == np.sign(ar[valid])).mean()
        ) if valid.any() else float("nan")
        rows.append(
            {
                "model": model_size,
                "params": KRONOS[model_size]["params"],
                "split": split,
                "context_len": context_len,
                "horizon": h,
                "n": int(valid.sum()),
                "ic_kronos": round(ic_kronos, 5),
                "ic_momentum": round(ic_mom, 5),
                "ic_edge": round(ic_kronos - ic_mom, 5),
                "mi_kronos": round(mi_kronos, 5),
                "mi_momentum": round(mi_mom, 5),
                "mi_edge": round(mi_kronos - mi_mom, 5),
                "dir_hit": round(hit, 4),
            }
        )
    elapsed = time.time() - t0
    return {"rows": rows, "elapsed_s": round(elapsed, 1), "n_anchors": len(anchors)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kronos-model", required=True, choices=list(KRONOS))
    ap.add_argument("--split", default="test",
                    choices=["train", "validation", "test"])
    ap.add_argument("--context-len", type=int, default=512)
    ap.add_argument("--pred-len", type=int, default=240)
    ap.add_argument("--n-anchors", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sample-count", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 8 anchors for end-to-end validation")
    ap.add_argument(
        "--out",
        default=os.path.join(
            PROJECT_ROOT, "autoresearch", "btcusdt_1min_kronos_forecast",
            "kronos_ic_results.jsonl",
        ),
    )
    args = ap.parse_args()

    if args.smoke:
        args.n_anchors = 8
        args.batch_size = 4

    spec = KRONOS[args.kronos_model]
    ctx = min(args.context_len, spec["max_context"])

    print(
        f"=== Kronos forecast IC gate ===\n"
        f"model={args.kronos_model} ({spec['params']}) "
        f"ctx={ctx} pred_len={args.pred_len} split={args.split} "
        f"anchors={args.n_anchors} batch={args.batch_size} "
        f"sample={args.sample_count}",
        flush=True,
    )

    res = run(
        model_size=args.kronos_model,
        split=args.split,
        context_len=ctx,
        pred_len=args.pred_len,
        n_anchors=args.n_anchors,
        batch_size=args.batch_size,
        sample_count=args.sample_count,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for r in res["rows"]:
            r["elapsed_s"] = res["elapsed_s"]
            r["smoke"] = args.smoke
            f.write(json.dumps(r) + "\n")

    print("\n=== results ===", flush=True)
    print(
        f"{'h':>4} {'n':>6} {'IC_kr':>8} {'IC_mom':>8} {'IC_edge':>8} "
        f"{'MI_kr':>8} {'MI_edge':>8} {'dir_hit':>8}"
    )
    for r in res["rows"]:
        print(
            f"{r['horizon']:>4} {r['n']:>6} {r['ic_kronos']:>8.4f} "
            f"{r['ic_momentum']:>8.4f} {r['ic_edge']:>8.4f} "
            f"{r['mi_kronos']:>8.4f} {r['mi_edge']:>8.4f} "
            f"{r['dir_hit']:>8.4f}"
        )
    print(f"\nelapsed {res['elapsed_s']}s for {res['n_anchors']} anchors → {args.out}")


if __name__ == "__main__":
    main()
