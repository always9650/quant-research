"""Extract Kronos hidden-state embeddings (路徑 B) — btcusdt_1min_kronos_embed.

對比已結案的 forecast-as-feature（路徑 A，壓成 1 維純量報酬，MI gate 失敗）。本工具擷取
Kronos Transformer 的 **post-norm hidden state**（`decode_s1` 第二回傳值 `x`，shape
[B, seq_len, d_model]），取 last position = 截至 anchor 的整段視窗 d_model 維 embedding。

關鍵：**無需 autoregressive 生成**。embedding 只要對 context 跑一次 `decode_s1` forward，
比 forecast（auto_regressive_inference 跑 pred_len 步）便宜 ~pred_len×、確定性、lookahead-safe
（anchor i 只看 data[i-ctx+1 : i+1]）。

前處理鏡像 KronosPredictor：per-window z-score + clip(±clip)，特徵欄
[open, high, low, close, volume, amount]（amount = volume × mean(ohlc) 若缺）。

輸出 Datas/{SYMBOL}_1min_kembed.npy：float32 (N, 1 + d_model)，col 0 = anchor unix 秒，
其餘 = embedding。配對 .txt 記 d_model 與 model/ctx。

--recon-check（Phase 0a 消毒）：tokenizer encode→decode 重建 OHLCV，量化是否抹平 7bps 微結構
（報 close 1-bar return 的 recon vs actual 相關係數；近 0 = 微結構被量化吃掉）。

用法：
  # 8-anchor smoke test（本地 MPS/CPU 驗證 pipeline）
  uv run python tools/kronos_embed/extract_kronos_embed.py --symbol BTCUSDT --smoke
  # Phase 0a 消毒
  uv run python tools/kronos_embed/extract_kronos_embed.py --symbol BTCUSDT --recon-check --n-anchors 2000
  # 全量（私有 GPU）：--stride 取樣以控算力（gate 階段 n>=5000 即足夠）
  uv run python tools/kronos_embed/extract_kronos_embed.py --symbol BTCUSDT --stride 64
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
VENDOR = os.path.join(PROJECT_ROOT, "tools", "feature_diagnostics", "kronos_vendor")
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

CTX_LEN = 512
DEV_END = pd.Timestamp("2022-01-01")  # 對齊 cross_sectional_probe，避免洩漏 test split
PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]


def load_ohlcv(symbol: str) -> pd.DataFrame:
    path = os.path.join(PROJECT_ROOT, "Datas", f"{symbol}_1min_OHLCV.npy")
    arr = np.load(path, allow_pickle=True)
    df = pd.DataFrame(arr, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def calc_stamp(ts: pd.Series) -> np.ndarray:
    return np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday, ts.dt.day, ts.dt.month],
                    axis=1).astype(np.float32)


def build_window(df: pd.DataFrame, i: int, ctx: int, clip: float):
    """Lookahead-safe 視窗 data[i-ctx+1 : i+1]，回傳 (x_norm (ctx,6), stamp (ctx,5))。"""
    w = df.iloc[i - ctx + 1 : i + 1]
    ohlc = w[["Open", "High", "Low", "Close"]].to_numpy(np.float32)
    vol = w["Volume"].to_numpy(np.float32)
    amount = vol * ohlc.mean(axis=1)
    x = np.concatenate([ohlc, vol[:, None], amount[:, None]], axis=1)  # (ctx, 6)
    mu, sd = x.mean(0), x.std(0)
    x = np.clip((x - mu) / (sd + 1e-5), -clip, clip)
    return x.astype(np.float32), calc_stamp(w["Date"]), (mu, sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--model", default="base", choices=["mini", "small", "base"])
    ap.add_argument("--ctx-len", type=int, default=CTX_LEN)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--stride", type=int, default=1,
                    help="anchor 取樣間隔（gate 階段可放大以控算力）")
    ap.add_argument("--anchor-ts", default=None,
                    help="cross-sectional 對齊：讀此 _ts.npy（int64 unix 秒，通常為 BTC anchor），"
                         "只在這些時間戳（且本 symbol 有足夠 ctx 歷史）抽 embedding；覆蓋 stride")
    ap.add_argument("--n-anchors", type=int, default=0,
                    help=">0 則只取前 N 個（經 stride 後）anchor")
    ap.add_argument("--smoke", action="store_true", help="8 anchors 端到端驗證")
    ap.add_argument("--recon-check", action="store_true",
                    help="Phase 0a：encode→decode 重建誤差 + close return recon 相關")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from model import Kronos, KronosTokenizer

    repo = {"mini": ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini"),
            "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small"),
            "base": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base")}
    tok_repo, mdl_repo = repo[args.model]

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"Loading {args.symbol}_1min_OHLCV.npy ...", flush=True)
    df = load_ohlcv(args.symbol)
    df = df[df["Date"] < DEV_END].reset_index(drop=True)
    print(f"  {len(df):,} rows (dev split <{DEV_END.date()})  "
          f"{df['Date'].iloc[0]} ~ {df['Date'].iloc[-1]}", flush=True)

    ctx = args.ctx_len
    if args.anchor_ts:
        # 在指定時間戳（BTC anchor）抽：exact match 本 symbol 的 grid，
        # 上市前 / 歷史不足 ctx 的 anchor 跳過（probe 端以 ts 交集對齊）。
        want = np.load(args.anchor_ts).astype(np.int64)
        own = (df["Date"].astype("int64") // 10**9).to_numpy()
        pos = pd.Series(np.arange(len(own)), index=own)
        hit = pos.reindex(want)
        ok = hit.notna().to_numpy()
        anchors = hit[ok].to_numpy().astype(np.int64)
        anchors = anchors[anchors >= ctx - 1]
        print(f"  anchor-ts: want={len(want):,} matched={len(anchors):,} "
              f"(missing={len(want)-len(anchors):,}: 上市前/缺 bar/不足 ctx)", flush=True)
    else:
        anchors = np.arange(ctx - 1, len(df))[:: args.stride]
    if args.smoke:
        anchors = anchors[:8]; args.batch_size = 4
    elif args.n_anchors > 0:
        anchors = anchors[: args.n_anchors]
    print(f"Anchors: {len(anchors):,}  (ctx={ctx}, stride={args.stride}, model={args.model}, "
          f"device={device})", flush=True)

    print(f"Loading Kronos-{args.model} ...", flush=True)
    tok = KronosTokenizer.from_pretrained(tok_repo).eval().to(device)
    mdl = Kronos.from_pretrained(mdl_repo).eval().to(device)
    d_model = mdl.d_model
    print(f"  d_model={d_model}", flush=True)

    embs, ts_out = [], []
    recon_close_ret_pred, recon_close_ret_act, recon_rmse = [], [], []
    t0 = time.time()
    n_batches = int(np.ceil(len(anchors) / args.batch_size))
    for b in range(n_batches):
        chunk = anchors[b * args.batch_size : (b + 1) * args.batch_size]
        xs, stamps, anchor_ts = [], [], []
        for i in chunk:
            x, st, _ = build_window(df, int(i), ctx, args.clip)
            xs.append(x); stamps.append(st)
            anchor_ts.append(df["Date"].iloc[int(i)])
        x_t = torch.from_numpy(np.stack(xs)).to(device)            # (B, ctx, 6)
        st_t = torch.from_numpy(np.stack(stamps)).to(device)       # (B, ctx, 5)
        with torch.no_grad():
            s1_ids, s2_ids = tok.encode(x_t, half=True)
            _, hidden = mdl.decode_s1(s1_ids, s2_ids, st_t)        # hidden (B, ctx, d_model)
            emb = hidden[:, -1, :].float().cpu().numpy()           # (B, d_model)
            if args.recon_check:
                recon = tok.decode([s1_ids, s2_ids], half=True).float().cpu().numpy()  # (B, ctx, 6)
        embs.append(emb)
        ts_out.extend(pd.Timestamp(t).value // 10**9 for t in anchor_ts)
        if args.recon_check:
            xnp = np.stack(xs)  # normalized
            for k in range(len(chunk)):
                close_act = xnp[k, :, 3]; close_rec = recon[k, :, 3]
                recon_close_ret_act.append(np.diff(close_act))
                recon_close_ret_pred.append(np.diff(close_rec))
                recon_rmse.append(np.sqrt(((xnp[k] - recon[k]) ** 2).mean()))
        if b % 10 == 0 or b == n_batches - 1:
            el = time.time() - t0
            done = min((b + 1) * args.batch_size, len(anchors))
            eta = el / done * (len(anchors) - done) if done else 0
            print(f"  batch {b+1}/{n_batches} ({done}/{len(anchors)})  {el:.0f}s  ETA {eta:.0f}s",
                  flush=True)

    emb_all = np.concatenate(embs, axis=0).astype(np.float32)
    ts_arr = np.asarray(ts_out, dtype=np.int64)  # int64：float32 在 ~1.5e9 量級會丟精度
    out_path = args.out or os.path.join(PROJECT_ROOT, "Datas", f"{args.symbol}_1min_kembed.npy")
    if not args.smoke:
        np.save(out_path, emb_all)                                   # (N, d_model) float32
        np.save(out_path.replace(".npy", "_ts.npy"), ts_arr)         # (N,) int64 unix 秒 sidecar
        with open(out_path.replace(".npy", ".txt"), "w") as f:
            f.write(f"emb_float32 (N,{d_model}); ts int64 sidecar _ts.npy\n"
                    f"d_model={d_model}\nmodel={args.model}\nctx={ctx}\nstride={args.stride}\n")
        print(f"\nSaved emb={emb_all.shape} + ts={ts_arr.shape} → {out_path}  ({time.time()-t0:.0f}s)", flush=True)
    else:
        print(f"\n[smoke] emb shape={emb_all.shape}  d_model={d_model}  "
              f"emb[0,:6]={emb_all[0,:6]}", flush=True)
        print(f"[smoke] emb finite={np.isfinite(emb_all).all()}  "
              f"std={emb_all.std():.4f}  mean|emb|={np.abs(emb_all).mean():.4f}", flush=True)

    if args.recon_check:
        ra = np.concatenate(recon_close_ret_act); rp = np.concatenate(recon_close_ret_pred)
        corr = np.corrcoef(ra, rp)[0, 1]
        print(f"\n[0a 消毒] n_windows={len(recon_rmse)}  per-col norm RMSE={np.mean(recon_rmse):.4f}",
              flush=True)
        print(f"[0a 消毒] close 1-bar return recon corr={corr:+.4f}  "
              f"(近 0 = 微結構被量化抹平 → 7bps edge 風險高)", flush=True)


if __name__ == "__main__":
    main()
