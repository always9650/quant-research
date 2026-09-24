#!/usr/bin/env python
"""Stage 6b G3 post-hoc — state-transition timing precision of the cloned policy vs the demo (user question 2026-09-18).

For a trained G3 model (target-state actions {0 S, 1 F, 2 L}) rolled out with argmax on a segment, compare the per-bar state with the
demo state and, more importantly, the *transitions* (F->L, F->S, L->S, S->L, L->F, S->F):
  recall@n  = share of demo transitions for which the model makes the SAME (from,to) transition within +-n bars
  prec@n    = share of model transitions matched by a demo transition of the same type within +-n bars
  lag       = model_t - demo_t for matched pairs (negative = model earlier)
plus per-bar state agreement, transitions per day (demo vs model), and the gross captured inside demo spans vs outside.
Train segment: first --n-train bars (demo parquet); valid segment: full (labels parquet). Record-only, no training.

well_bcretest1 P2 extension (2026-09-18, flag-gated; defaults reproduce the original behaviour):
  --train-windows K --window-len W --exclude-front E --win-seed S
      K random train windows of W bars with start ~ U[slide_window+E, N_train-W] (numpy rng S), each rolled out from a
      flat position via reset(options={"episode_start": t0}); plus one "train_front" window at the fixed start.
      Per-window rows carry segment=train_w{i}; the across-window median is emitted as segment=train_med.
  chance baselines per n (analytical, Poisson): recall_chance = sum_k nd_k*(1-exp(-lam_k*(2n+1)))/sum nd_k with lam_k = model
      transitions of type k per bar; precision_chance likewise with the demo rate. Shift null: 20 circular shifts (>= min(1 day, n/4)) of the
      model state -> recall@n p95 (recall_null_p95). excess_trans_per_day = unmatched model transitions per day at that n.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts"))
from demo_agreement import build_hp  # noqa: E402

REP = ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
TYPES = [(0, 1), (0, -1), (1, -1), (-1, 1), (1, 0), (-1, 0)]
TNAME = {(0, 1): "F->L", (0, -1): "F->S", (1, -1): "L->S", (-1, 1): "S->L", (1, 0): "L->F", (-1, 0): "S->F"}
NS = (0, 1, 2, 3, 5, 10, 30)


def rollout(hp, segment, model, n_max, start=None, data=None):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from modules.load_data import DataLoader
    from modules.make_env import make_env
    if data is None: data = DataLoader(hp).prepare_all_data(hp.symbols)
    datas = data.valid_datas if segment == "valid" else data.train_datas
    env = DummyVecEnv([make_env(datas=datas, mode=segment, hp=hp, trainer=None, config={"drop_column": []})])
    if start is not None: env.set_options({"episode_start": int(start)})
    obs = env.reset(); dates, pos, close = [], [], []
    with torch.no_grad():
        for _ in range(n_max):
            mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
            a, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, dones, infos = env.step(np.asarray(a).reshape(1, -1)); info = infos[0]
            dates.append(pd.Timestamp(info["Date"])); pos.append(int(np.sign(float(info["current_position"]))))
            close.append(float(info.get("current_price", np.nan)))
            if dones[0]: break
    env.close()
    return pd.DatetimeIndex(dates), np.array(pos), np.array(close)


def transitions(state: np.ndarray):
    ch = np.flatnonzero(np.diff(state)) + 1
    return [(int(t), int(state[t - 1]), int(state[t])) for t in ch]


def match(dem, mod, n):
    """greedy one-to-one matching of same-type transitions within |dt| <= n; returns matched pairs (t_d, t_m)."""
    pairs = []
    by_type = {}
    for t, a, b in mod: by_type.setdefault((a, b), []).append(t)
    used = {k: np.zeros(len(v), bool) for k, v in by_type.items()}
    for t, a, b in dem:
        cand = by_type.get((a, b)); 
        if cand is None: continue
        c = np.asarray(cand); ok = (np.abs(c - t) <= n) & ~used[(a, b)]
        if ok.any():
            j = np.flatnonzero(ok)[np.argmin(np.abs(c[ok] - t))]; used[(a, b)][j] = True; pairs.append((t, int(c[j]), (a, b)))
    return pairs


def _chance(dem, mod, n_bars, nn):
    """Poisson chance recall / precision at +-nn given per-type rates."""
    cd = {ty: sum(1 for t in dem if (t[1], t[2]) == ty) for ty in TYPES}
    cm = {ty: sum(1 for t in mod if (t[1], t[2]) == ty) for ty in TYPES}
    w = 2 * nn + 1
    rec = sum(cd[ty] * (1 - np.exp(-cm[ty] / n_bars * w)) for ty in TYPES) / max(sum(cd.values()), 1)
    prec = sum(cm[ty] * (1 - np.exp(-cd[ty] / n_bars * w)) for ty in TYPES) / max(sum(cm.values()), 1)
    return float(rec), float(prec)


def _shift_null(d, m, nn, n_draws=20, seed=0):
    """位移量 lo = min(1 day, n/4)；n 太短時位移短於一天，null 會偏樂觀，故下界明確擋下。"""
    rng = np.random.default_rng(seed); dem = transitions(d); out = []
    n = len(m); lo = min(1440, n // 4)
    if lo < 1 or n - lo <= lo:
        raise ValueError(
            f"_shift_null 序列過短：n={n}、lo=min(1440, n//4)={lo} → 位移區間 [lo, n−lo) 為空，"
            f"無法產生 shift null。請加長 segment（--window-len）或關掉 shift null。"
        )
    if lo < 1440:
        print(f"  [warn] shift null 位移下界 {lo} bars < 1 day（n={n} 偏短），null 可能偏樂觀",
              file=sys.stderr)
    for _ in range(n_draws):
        k = int(rng.integers(lo, n - lo)); ms = np.roll(m, k)
        out.append(len(match(dem, transitions(ms), nn)) / max(len(dem), 1))
    return float(np.percentile(out, 95))


def analyse(label, segment, ts, mstate, dstate, close, shift_null=False):
    ok = dstate >= -1; ok &= ~np.isnan(dstate.astype(float))
    m = mstate[ok]; d = dstate[ok].astype(int); n = len(d); days = n / 1440
    rows = []
    agree = float((m == d).mean()); cls_agree = {k: float((m[d == k] == k).mean()) if (d == k).any() else np.nan for k in (-1, 0, 1)}
    dem, mod = transitions(d), transitions(m)
    base = dict(label=label, segment=segment, n_bars=n, days=round(days, 1), agree=round(agree, 4), agree_S=round(cls_agree[-1], 4), agree_F=round(cls_agree[0], 4), agree_L=round(cls_agree[1], 4),
                demo_trans_per_day=round(len(dem) / days, 2), model_trans_per_day=round(len(mod) / days, 2))
    for nn in NS:
        pairs = match(dem, mod, nn)
        rc, pc = _chance(dem, mod, n, nn)
        rec = dict(base, n=nn, recall=round(len(pairs) / max(len(dem), 1), 4), precision=round(len(pairs) / max(len(mod), 1), 4),
                   recall_chance=round(rc, 4), precision_chance=round(pc, 4),
                   excess_trans_per_day=round((len(mod) - len(pairs)) / days, 2))
        if shift_null and nn <= 10: rec["recall_null_p95"] = round(_shift_null(d, m, nn), 4)
        if pairs:
            lag = np.array([p[1] - p[0] for p in pairs]); rec.update(lag_med=float(np.median(lag)), early=round(float((lag < 0).mean()), 3), ontime=round(float((lag == 0).mean()), 3), late=round(float((lag > 0).mean()), 3))
        for ty in TYPES:
            nd = sum(1 for t in dem if (t[1], t[2]) == ty); nm = sum(1 for p in pairs if p[2] == ty)
            rec[f"rec_{TNAME[ty]}"] = round(nm / nd, 3) if nd else np.nan; rec[f"nd_{TNAME[ty]}"] = nd
        rows.append(rec)
    # gross captured inside / outside demo spans (log-return of close, state acts on next bar)
    lc = np.log(close[ok]); r = np.concatenate([[0.0], np.diff(lc)]) * 1e4
    m_lag = np.concatenate([[0], m[:-1]]); d_lag = np.concatenate([[0], d[:-1]])
    g_model = m_lag * r; g_demo = d_lag * r; inside = d_lag != 0
    econ = dict(label=label, segment=segment, demo_gross_bps_day=round(g_demo.sum() / days, 1), model_gross_bps_day=round(g_model.sum() / days, 1),
                model_gross_inside_demo=round(g_model[inside].sum() / days, 1), model_gross_outside_demo=round(g_model[~inside].sum() / days, 1),
                model_active_share=round(float((m != 0).mean()), 3), demo_active_share=round(float((d != 0).mean()), 3),
                model_cost_bps_day=round(len(mod) * 7.0 / days, 1), demo_cost_bps_day=round(len(dem) * 7.0 / days, 1))
    return rows, econ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1min_s5.yaml"); ap.add_argument("--fold", default="F3")
    ap.add_argument("--folds-json", default="autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json")
    ap.add_argument("--arm", default="demo_he_n3_c40"); ap.add_argument("--models", nargs="+", required=True, help="label=path")
    ap.add_argument("--n-train", type=int, default=200_000); ap.add_argument("--n-valid", type=int, default=10**7)
    ap.add_argument("--out", default="stage6b_transition_timing")
    ap.add_argument("--train-windows", type=int, default=0, help="P2: K random train windows (0 = original first-n-train mode)")
    ap.add_argument("--window-len", type=int, default=50_000); ap.add_argument("--exclude-front", type=int, default=20_000)
    ap.add_argument("--win-seed", type=int, default=0); ap.add_argument("--shift-null", action="store_true")
    ap.add_argument("--out-dir", default=str(REP))
    args = ap.parse_args(); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    from sb3_contrib import MaskablePPO
    hp = build_hp(args.config, args.fold, folds_json=args.folds_json)
    demo = pd.read_parquet(ROOT / "Datas" / f"s6b_demo_{args.fold}_{args.arm}_d1.parquet").set_index("ts")["demo_action"]
    dtrain = demo.map({0: -1, 1: 0, 2: 1, -1: np.nan})
    lab = pd.read_parquet(ROOT / "Datas" / f"s6b_labels_{args.fold}_valid_d1.parquet").set_index("ts")[args.arm]
    dvalid = lab.map({1: 1, -1: -1, 0: 0, 3: 0})
    rows, econs = [], []
    from modules.load_data import DataLoader
    data = DataLoader(hp).prepare_all_data(hp.symbols)
    n_train = len(next(iter(data.train_datas.values()))); sw = hp.slide_window
    jobs = [("valid", dvalid, args.n_valid, None)]
    if args.train_windows > 0:
        rng = np.random.default_rng(args.win_seed)
        starts = sorted(int(x) for x in rng.integers(sw + args.exclude_front, n_train - args.window_len, size=args.train_windows))
        jobs = [("train_front", dtrain, args.window_len, sw)] + [(f"train_w{i}", dtrain, args.window_len, s0) for i, s0 in enumerate(starts)] + jobs
        print(f"[windows] n_train {n_train} starts {starts}", flush=True)
    else:
        jobs = [("train", dtrain, args.n_train, None)] + jobs
    for spec in args.models:
        label, path = spec.split("=", 1); model = MaskablePPO.load(path, device="cpu")
        for segment, dser, nmax, start in jobs:
            t0 = time.time(); ts, pos, close = rollout(hp, "valid" if segment == "valid" else "train", model, nmax, start=start, data=data)
            ds = dser.reindex(ts).to_numpy(float); keep = ~np.isnan(ds)
            r, e = analyse(label, segment, ts[keep], pos[keep], ds[keep].astype(int), close[keep], shift_null=args.shift_null)
            if start is not None:
                for x in r: x["start"] = start
                e["start"] = start
            rows += r; econs.append(e)
            pd.DataFrame({"ts": ts[keep], "model": pos[keep], "demo": ds[keep].astype(int)}).to_parquet(out_dir / f"{args.out}_{label}_{segment}_bars.parquet", index=False)
            print(f"{label} {segment}: {len(ts)} bars ({time.time() - t0:.0f}s) agree {r[0]['agree']} recall@0..3 {[x['recall'] for x in r[:4]]} chance@3 {r[3]['recall_chance']}", flush=True)
    df = pd.DataFrame(rows)
    if args.train_windows > 0:   # across-window median (numeric cols), segment = train_med
        w = df[df.segment.str.startswith("train_w")]
        med = w.groupby(["label", "n"], sort=False).median(numeric_only=True).reset_index(); med["segment"] = "train_med"
        df = pd.concat([df, med], ignore_index=True)
    df.to_csv(out_dir / f"{args.out}.tsv", sep="\t", index=False); pd.DataFrame(econs).to_csv(out_dir / f"{args.out}_econ.tsv", sep="\t", index=False)
    print("wrote", out_dir / f"{args.out}.tsv")


if __name__ == "__main__":
    main()
