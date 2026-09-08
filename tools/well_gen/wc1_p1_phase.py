"""well_clock1 P1 — minute-level phase sweep of the W1 decision time (spec Q2/Q3).
(a) whole-shift: signal (sig168 / sig720 from 1-min closes) and execution both at t_φ = dec_time + φ;
(b) pure execution delay: signal fixed at dec_time, fills at dec_time + δ.
Carriers: nokeep = sig168 × agree720 × vol_size (primary), full = × wg2 keep (held at its 4h value), sigonly = sig168 × vol_size.
Daily equal-weight portfolio Sharpe_mf on the wg8 valid union (2021-01-01 → 2024-12-10) + full dev; paired 7-day block bootstrap;
shuffled-sign reference band; flip subset slope (bps/hour). Zero model."""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from wc1_common import (UNIVERSE9, price_fn, load_segments, funding_sum, sharpe, sharpe_ex2021, block_bootstrap_delta, MAKER, REP,
                        PHASES_MIN, DELAYS_MIN, VALID_START, MIN, H24, H168, H720, md)

def positions(seg, s1, s7, keep):
    agree = (s1 == s7).astype(float); vs = seg.vol_size.to_numpy()
    return {"nokeep": s1 * agree * vs, "full": s1 * agree * vs * keep, "sigonly": s1 * vs}

def net_of(seg, pos, ret, fund):
    prev = pd.Series(pos, index=seg.index).groupby(seg.sym.to_numpy()).shift(1).fillna(0.0).to_numpy()
    return pos * ret - np.abs(pos - prev) * MAKER - pos * fund, np.abs(pos - prev)

def main(n_boot=1000, n_shuf=100, seed=0):
    t0 = time.time(); seg = load_segments()
    from tools.well_gen.wg8_common import wg2_keep
    keep = np.nan_to_num(wg2_keep(seg), nan=1.0)
    P = {s: price_fn(s) for s in UNIVERSE9}
    def Pv(t):  # vectorised over the segment table
        out = np.full(len(seg), np.nan)
        for s in UNIVERSE9:
            m = (seg.sym == s).to_numpy(); out[m] = P[s](t[m])
        return out
    dec = pd.DatetimeIndex(seg.dec_time)
    # common validity mask: every phase needs P(t−720h) … P(t+24h) available
    ok = np.ones(len(seg), bool)
    for ph in (-240, 240):
        t = dec + pd.Timedelta(minutes=ph); ok &= np.isfinite(Pv(t - H720)) & np.isfinite(Pv(t + H24))
    seg = seg[ok].reset_index(drop=True); keep = keep[ok]; dec = pd.DatetimeIndex(seg.dec_time)
    print(f"segments usable {len(seg)} / {ok.size}", flush=True)
    # reproduce W1 4h table at φ=0 (sanity)
    s1_0 = np.sign(Pv(dec) - Pv(dec - H168)); s7_0 = np.sign(Pv(dec) - Pv(dec - H720))
    rep = dict(sig1_eq=float((s1_0 == seg.sig1.to_numpy()).mean()), sig7_eq=float((s7_0 == seg.sig7.to_numpy()).mean()),
               fwd_eq=float((np.abs(Pv(dec + H24) / Pv(dec) - 1 - seg.seg_fwd.to_numpy()) < 1e-9).mean()))
    print("sanity", rep, flush=True)
    fund_seg = {}
    def fund_at(t_open):
        out = np.full(len(seg), np.nan)
        for s in UNIVERSE9:
            m = (seg.sym == s).to_numpy(); out[m] = funding_sum(s, t_open[m], t_open[m] + H24)
        return out
    day = seg.day.to_numpy(); valid_m = (seg.ts >= VALID_START).to_numpy()
    def daily(net, mask=None):
        m = np.ones(len(net), bool) if mask is None else mask
        return pd.Series(net[m]).groupby(day[m]).mean()
    rows = []; curves = {}; flip_rows = []
    modes = [("shift", ph) for ph in PHASES_MIN] + [("delay", d) for d in DELAYS_MIN]
    pos0 = None
    for mode, ph in modes:
        t = dec + pd.Timedelta(minutes=ph)
        if mode == "shift":
            s1 = np.sign(Pv(t) - Pv(t - H168)); s7 = np.sign(Pv(t) - Pv(t - H720)); posd = positions(seg, s1, s7, keep)
            if ph == 0: pos0 = posd
        else:
            posd = pos0
        ret = Pv(t + H24) / Pv(t) - 1.0; fund = fund_at(t)
        for car, pos in posd.items():
            net, turn = net_of(seg, pos, ret, fund); curves[(mode, ph, car)] = net
            dv = daily(net, valid_m); dd = daily(net)
            rows.append(dict(mode=mode, phase_min=ph, carrier=car, sharpe_valid=sharpe(dv), ex2021=sharpe_ex2021(dv), sharpe_dev=sharpe(dd),
                             net_bps_valid=float(net[valid_m].mean() * 1e4), expo=float((pos[valid_m] != 0).mean()), turn=float(turn[valid_m].mean()),
                             **{f"y{y}": sharpe(dv[dv.index.year == y]) for y in (2021, 2022, 2023, 2024)}))
    res = pd.DataFrame(rows)
    # paired block bootstrap vs φ=0 (same mode/carrier), valid window; per-sym sign agreement
    for i, rw in res.iterrows():
        base = curves[(rw["mode"], 0, rw.carrier)]; cur = curves[(rw["mode"], rw.phase_min, rw.carrier)]
        d, lo, hi = block_bootstrap_delta(daily(cur, valid_m), daily(base, valid_m), n=n_boot, seed=seed)
        res.loc[i, ["delta", "ci_lo", "ci_hi"]] = d, lo, hi
        cnt = 0
        for s in UNIVERSE9:
            m = (seg.sym == s).to_numpy() & valid_m
            cnt += int(np.sign(sharpe(pd.Series(cur[m]).groupby(day[m]).mean()) - sharpe(pd.Series(base[m]).groupby(day[m]).mean())) == np.sign(d)) if d != 0 else 0
        res.loc[i, "syms_same_sign"] = cnt
    # shuffled-sign reference band (nokeep, shift mode): permute segment positions within symbol, same permutation across phases
    rng = np.random.default_rng(seed); ref = {ph: [] for ph in PHASES_MIN}
    perms = []
    for _ in range(n_shuf):
        p = np.arange(len(seg))
        for s in UNIVERSE9:
            idx = np.where((seg.sym == s).to_numpy())[0]; p[idx] = rng.permutation(idx)
        perms.append(p)
    cache = {}
    for ph in PHASES_MIN:
        t = dec + pd.Timedelta(minutes=ph); ret = Pv(t + H24) / Pv(t) - 1.0; fund = fund_at(t)
        s1 = np.sign(Pv(t) - Pv(t - H168)); s7 = np.sign(Pv(t) - Pv(t - H720)); pos = positions(seg, s1, s7, keep)["nokeep"]
        cache[ph] = (pos, ret, fund)
    for p in perms:
        base = None
        for ph in PHASES_MIN:
            pos, ret, fund = cache[ph]; net, _ = net_of(seg, pos[p], ret, fund); sh = sharpe(daily(net, valid_m))
            if ph == 0: base = sh
            ref[ph].append(sh)
    for ph in PHASES_MIN:
        arr = np.array(ref[ph]) - np.array(ref[0]); m = (res["mode"] == "shift") & (res.phase_min == ph) & (res.carrier == "nokeep")
        res.loc[m, "shuf_delta_std"] = float(arr.std()); res.loc[m, "shuf_delta_p95abs"] = float(np.quantile(np.abs(arr), 0.95))
    res.to_csv(REP / "wc1_p1_phase.tsv", sep="\t", index=False, float_format="%.4f")
    # flip subset (pure delay, nokeep): segments whose position changes at φ=0
    pos = pos0["nokeep"]; prev = pd.Series(pos, index=seg.index).groupby(seg.sym.to_numpy()).shift(1).fillna(0.0).to_numpy()
    flip = (np.abs(pos - prev) > 1e-12) & valid_m; n_flip = int(flip.sum())
    base_net = curves[("delay", 0, "nokeep")][flip]
    for d in DELAYS_MIN:
        net = curves[("delay", d, "nokeep")][flip]; diff = net - base_net
        bs = np.array([np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(n_boot)])
        flip_rows.append(dict(delay_min=d, n_flip=n_flip, mean_net_bps=float(net.mean() * 1e4), delta_bps=float(diff.mean() * 1e4),
                              ci_lo_bps=float(np.quantile(bs, 0.025) * 1e4), ci_hi_bps=float(np.quantile(bs, 0.975) * 1e4)))
    fl = pd.DataFrame(flip_rows); x = fl.delay_min.to_numpy() / 60.0; y = fl.delta_bps.to_numpy(); slope = float(np.polyfit(x, y, 1)[0])
    fl.to_csv(REP / "wc1_p1_flip.tsv", sep="\t", index=False, float_format="%.4f")
    # report
    L = ["# well_clock1 P1 — W1 決策時刻分鐘級相位掃描", "", f"可用段 {len(seg)}（需 P(t−720h)…P(t+24h+240min) 皆在 dev 內）；φ=0 對 4h 段表重現：sig1 {rep['sig1_eq']:.4f} / sig7 {rep['sig7_eq']:.4f} / seg_fwd {rep['fwd_eq']:.4f}",
         f"比較窗 = valid 聯集 2021-01-01 → 2024-12-10；會計 maker 2 bps + funding 實算；bootstrap 7 日區塊 × {n_boot}；shuffled-sign 參照 {n_shuf} 次。", ""]
    for mode in ("shift", "delay"):
        L += [f"## {'(a) 整體相位' if mode == 'shift' else '(b) 純執行延遲'}", ""]
        for car in ("nokeep", "full", "sigonly"):
            sub = res[(res["mode"] == mode) & (res.carrier == car)][["phase_min", "sharpe_valid", "delta", "ci_lo", "ci_hi", "ex2021", "sharpe_dev", "net_bps_valid", "expo", "turn", "syms_same_sign", "y2021", "y2022", "y2023", "y2024"] + (["shuf_delta_std", "shuf_delta_p95abs"] if (mode == "shift" and car == "nokeep") else [])]
            L += [f"### carrier = {car}", "", md(sub.reset_index(drop=True)), ""]
    L += ["## 翻倉子集（純執行延遲，nokeep，valid）", "", md(fl), "", f"OLS 斜率 = **{slope:+.3f} bps / 小時**（δ 0→240 min）", ""]
    # gate
    nk = res[(res["mode"] == "shift") & (res.carrier == "nokeep")].set_index("phase_min")
    sig60 = all((nk.loc[ph, "ci_lo"] > 0) or (nk.loc[ph, "ci_hi"] < 0) for ph in (-60, 60))
    mono = bool(np.all(np.diff([abs(nk.loc[ph, "delta"]) for ph in (0, 1, 5, 15, 60, 120, 240)]) >= 0)) or bool(np.all(np.diff([abs(nk.loc[ph, "delta"]) for ph in (0, -1, -5, -15, -60, -120, -240)]) >= 0))
    L += ["## 判定（主載體 nokeep、整體相位）", "", f"- \\|ΔSharpe(±60)\\| 超出 bootstrap CI95：{'是' if sig60 else '否'}（Δ(−60) {nk.loc[-60, 'delta']:+.3f} [{nk.loc[-60, 'ci_lo']:+.3f}, {nk.loc[-60, 'ci_hi']:+.3f}]；Δ(+60) {nk.loc[60, 'delta']:+.3f} [{nk.loc[60, 'ci_lo']:+.3f}, {nk.loc[60, 'ci_hi']:+.3f}]）",
          f"- \\|Δ\\| 於 \\|φ\\| 單調：{'是' if mono else '否'}", f"- 曲線極差 max−min Sharpe(φ) = {nk.sharpe_valid.max() - nk.sharpe_valid.min():.3f}；shuffled-sign 參照 \\|Δ\\| p95 於 ±240 = {nk.loc[240, 'shuf_delta_p95abs']:.3f} / {nk.loc[-240, 'shuf_delta_p95abs']:.3f}",
          f"- 純執行延遲翻倉斜率 {slope:+.3f} bps/h（P-1 預測 \\|斜率\\| ≤ 2）", "", f"**結論：{'1-min 反應速度具經濟價值（反 P-1）' if (sig60 and mono) else 'P-1 成立 — 相位曲線於 ±240 min 平坦，1-min 於 W1 方向層零價值'}**", "", f"耗時 {time.time() - t0:.0f}s"]
    (REP / "wc1_p1_phase.md").write_text("\n".join(L) + "\n"); print("\n".join(L[-8:]))

if __name__ == "__main__": main()
