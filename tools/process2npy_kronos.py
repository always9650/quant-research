"""Materialise Kronos-mini@1hour h=240 predictions for Phase B.

Produces Datas/BTCUSDT_kronos_1h240.npy — a (N, 2) object array with columns
[hour_timestamp (Timestamp), pred_ret_240 (float)] covering the full dataset.

Lookahead-safe: at anchor i the model only sees data[i-ctx_len+1 : i+1].
The output is indexed by the anchor hour timestamp (NOT t+240h), so RL features
can be merged by flooring any 1min timestamp to its containing hour.

Usage (full materialize, ~2.5hr on RTX 4060 Ti):
  uv run python tools/process2npy_kronos.py

Smoke test (~30s):
  uv run python tools/process2npy_kronos.py --smoke

Override output path:
  uv run python tools/process2npy_kronos.py --out Datas/BTCUSDT_kronos_1h240.npy
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
VENDOR = os.path.join(os.path.dirname(__file__), "feature_diagnostics", "kronos_vendor")
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

OHLCV_1H = os.path.join(PROJECT_ROOT, "Datas", "BTCUSDT_1hour_OHLCV.npy")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "Datas", "BTCUSDT_kronos_1h240.npy")
CTX_LEN = 512
PRED_LEN = 240
HORIZON = 240   # pred_close[239] → 240 bars ahead
BATCH_SIZE = 64


def load_1hour() -> pd.DataFrame:
    arr = np.load(OHLCV_1H, allow_pickle=True)
    df = pd.DataFrame(arr, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--ctx-len", type=int, default=CTX_LEN)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 8 anchors for end-to-end validation")
    _fp16_default = __import__("torch").cuda.is_available()
    ap.add_argument("--fp16", action="store_true", default=_fp16_default)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from model import Kronos, KronosTokenizer, KronosPredictor

    print("Loading BTCUSDT_1hour_OHLCV.npy ...", flush=True)
    df = load_1hour()
    print(f"  {len(df)} rows  {df['Date'].iloc[0]} ~ {df['Date'].iloc[-1]}", flush=True)

    ctx = args.ctx_len
    # Anchor range: first usable to last with full prediction window
    lo = ctx                    # need ctx bars of history
    hi = len(df) - PRED_LEN     # need PRED_LEN bars of future (not needed for generation,
                                 # but keep consistent with IC tool convention)
    anchors = np.arange(lo, hi)
    if args.smoke:
        anchors = anchors[:8]
        args.batch_size = 4

    print(f"Anchors: {len(anchors)}  (ctx={ctx}, pred_len={PRED_LEN}, horizon={HORIZON})", flush=True)

    print("Loading Kronos-mini ...", flush=True)
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
    mdl = Kronos.from_pretrained("NeoQuasar/Kronos-mini")
    mdl.eval()
    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = KronosPredictor(mdl, tok, device=device, max_context=ctx, use_fp16=args.fp16)
    print(f"  device={device}  fp16={args.fp16}", flush=True)

    price_cols = ["Open", "High", "Low", "Close", "Volume"]
    lower_map = {c: c.lower() for c in price_cols}

    timestamps: list = []
    pred_rets: list = []

    t0 = time.time()
    n_batches = int(np.ceil(len(anchors) / args.batch_size))
    for b in range(n_batches):
        chunk = anchors[b * args.batch_size : (b + 1) * args.batch_size]
        df_list, xts_list, yts_list, anchor_close, anchor_ts = [], [], [], [], []
        for i in chunk:
            ctx_df = df.iloc[i - ctx + 1 : i + 1]
            fut_df = df.iloc[i + 1 : i + 1 + PRED_LEN]
            df_list.append(ctx_df[price_cols].rename(columns=lower_map).reset_index(drop=True))
            xts_list.append(ctx_df["Date"].reset_index(drop=True))
            yts_list.append(fut_df["Date"].reset_index(drop=True))
            anchor_close.append(df["Close"].iloc[i])
            anchor_ts.append(df["Date"].iloc[i])

        preds = predictor.predict_batch(
            df_list, xts_list, yts_list, pred_len=PRED_LEN,
            T=1.0, top_p=0.9, sample_count=1, verbose=False,
        )

        for k in range(len(chunk)):
            c0 = anchor_close[k]
            pclose = preds[k]["close"].values
            pred_ret = float(np.log(max(pclose[HORIZON - 1], 1e-9) / c0))
            timestamps.append(anchor_ts[k])
            pred_rets.append(pred_ret)

        if b % 20 == 0 or b == n_batches - 1:
            el = time.time() - t0
            done = min((b + 1) * args.batch_size, len(anchors))
            eta = el / done * (len(anchors) - done) if done > 0 else 0
            print(
                f"batch {b+1}/{n_batches}  ({done}/{len(anchors)} anchors)"
                f"  {el:.0f}s elapsed  ETA {eta:.0f}s",
                flush=True,
            )

    # Build output array: (N, 2) object dtype — consistent with other OHLCV npy files
    out_arr = np.empty((len(timestamps), 2), dtype=object)
    out_arr[:, 0] = timestamps
    out_arr[:, 1] = pred_rets

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out, out_arr)
    elapsed = time.time() - t0
    print(f"\nSaved {len(timestamps)} rows → {args.out}  ({elapsed:.0f}s)", flush=True)

    # Save column list (consistent with process2npy.py convention)
    txt_path = args.out.replace(".npy", ".txt")
    with open(txt_path, "w") as f:
        f.write("Date\npred_ret_240\n")
    print(f"Columns → {txt_path}", flush=True)


if __name__ == "__main__":
    main()
