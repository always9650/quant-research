"""One-time: v3 feature distribution — Train vs Test, pooled vs per-symbol.

Full universe (manifest), two feature sets:
  * full_109   — all v3 features (cap0)
  * stable_49  — cap20 + drop {weekday, Volatility_Ratio, Gap_Volatility}

Normalize = zscore (rolling max(window_sizes)=100) + hard clip [-3,3]  (campaign default).
Split at train_end=2022-01-01 (Train: Date<te ; Test: Date>=te).

POOLED    : stack all bars of all symbols; one Train dist vs one Test dist per feature.
            (mean/std/min/max exact streaming; p1/p50/p99 from <=100 rows/symbol subsample)
PER-SYMBOL: compute Train & Test stats per symbol, then aggregate across symbols
            (median / IQR of within-name Δ). Isolates temporal drift from composition.

Output: markdown table file.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

ROOT = "~/Documents/RLHF_Quant"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from tools.feature_diagnostics._lib import build_processor, feature_columns_of
from tools.feature_diagnostics.dist_stable.domain_diag import build_hp, filter_features
from modules.load_data import DataLoader

SKIP_PREFIXES = ("RSI_", "BB_Position_", "BB_Width_", "Regime_")  # kept RAW (not z-scored)
DROP_49 = ["weekday", "Volatility_Ratio", "Gap_Volatility"]
TRAIN_END = pd.Timestamp("2022-01-01")
SUBSAMPLE_PER_SYM = 100   # rows/symbol/split for pooled percentiles
MIN_TR, MIN_TE = 50, 20   # per-symbol minimum finite rows to count


def is_raw(feat):
    return any(feat.startswith(p) for p in SKIP_PREFIXES)


class PooledAcc:
    """Streaming exact mean/std/min/max + subsample reservoir for percentiles."""
    def __init__(self, nfeat):
        self.n = np.zeros(nfeat)
        self.s = np.zeros(nfeat)
        self.ss = np.zeros(nfeat)
        self.mn = np.full(nfeat, np.inf)
        self.mx = np.full(nfeat, -np.inf)
        self.samp = [[] for _ in range(nfeat)]

    def add(self, X, rng):
        # X: (rows, nfeat) may contain nan/inf
        fin = np.isfinite(X)
        Xz = np.where(fin, X, 0.0)
        self.n += fin.sum(0)
        self.s += (Xz * fin).sum(0)
        self.ss += (Xz * Xz * fin).sum(0)
        Xmn = np.where(fin, X, np.inf)
        Xmx = np.where(fin, X, -np.inf)
        self.mn = np.minimum(self.mn, Xmn.min(0))
        self.mx = np.maximum(self.mx, Xmx.max(0))
        # subsample rows for percentiles
        m = min(SUBSAMPLE_PER_SYM, len(X))
        idx = rng.choice(len(X), m, replace=False) if len(X) > m else np.arange(len(X))
        for j in range(X.shape[1]):
            col = X[idx, j]
            col = col[np.isfinite(col)]
            if len(col):
                self.samp[j].append(col)

    def finalize(self):
        mean = self.s / np.maximum(self.n, 1)
        var = self.ss / np.maximum(self.n, 1) - mean ** 2
        std = np.sqrt(np.clip(var, 0, None))
        p1 = np.full(len(mean), np.nan); p50 = p1.copy(); p99 = p1.copy()
        for j in range(len(mean)):
            if self.samp[j]:
                v = np.concatenate(self.samp[j])
                p1[j], p50[j], p99[j] = np.percentile(v, [1, 50, 99])
        mn = np.where(np.isfinite(self.mn), self.mn, np.nan)
        mx = np.where(np.isfinite(self.mx), self.mx, np.nan)
        return dict(mean=mean, std=std, min=mn, max=mx, p1=p1, p50=p50, p99=p99, n=self.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv")
    ap.add_argument("--out", default="autoresearch/feature_diag/tw_dist_stable/train_test_feature_dist.md")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    syms = man["symbol"].tolist()
    if args.limit:
        syms = syms[:args.limit]

    hp = build_hp("v3", "zscore", enable_volume=True)
    loader = DataLoader(hp)
    processor = build_processor(hp)
    rng = np.random.RandomState(0)

    feats = None
    # pooled accumulators (filled after we know feats)
    pool = {}
    # per-symbol Δ accumulators: feature -> lists
    ps = None
    processed = skipped = 0

    for k, sym in enumerate(syms):
        raw = None
        for df, s in loader.load_stocks([sym], force_raw=True):
            if s == sym and df is not None and not df.empty:
                raw = df; break
        if raw is None:
            skipped += 1; continue
        proc = processor.process(raw.copy())
        if "Date" not in proc.columns:
            skipped += 1; continue
        proc["Date"] = pd.to_datetime(proc["Date"])
        if feats is None:
            feats = feature_columns_of(proc)
            pool["Train"] = PooledAcc(len(feats))
            pool["Test"] = PooledAcc(len(feats))
            ps = {f: {"dmean": [], "dstd": [], "tr_mean": [], "te_mean": []} for f in feats}
        common = [c for c in feats if c in proc.columns]
        if len(common) != len(feats):
            skipped += 1; continue
        tr = proc[proc["Date"] < TRAIN_END]
        te = proc[proc["Date"] >= TRAIN_END]
        Xtr = tr[feats].to_numpy(dtype=np.float64)
        Xte = te[feats].to_numpy(dtype=np.float64)
        if len(Xtr):
            pool["Train"].add(Xtr, rng)
        if len(Xte):
            pool["Test"].add(Xte, rng)
        # per-symbol within-name Δ (only features with enough finite rows both sides)
        for j, f in enumerate(feats):
            a = Xtr[:, j]; b = Xte[:, j]
            a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
            if len(a) >= MIN_TR and len(b) >= MIN_TE:
                ma, mb = a.mean(), b.mean()
                ps[f]["dmean"].append(mb - ma)
                ps[f]["dstd"].append(b.std() - a.std())
                ps[f]["tr_mean"].append(ma)
                ps[f]["te_mean"].append(mb)
        processed += 1
        if processed % 100 == 0:
            print(f"  {processed} processed, {skipped} skipped", flush=True)

    print(f"done: {processed} processed, {skipped} skipped, {len(feats)} features", flush=True)

    pt = pool["Train"].finalize()
    pe = pool["Test"].finalize()

    subset_49 = filter_features(feats, 20, DROP_49)
    sets = {"stable_49": subset_49, "full_109": feats}

    def agg_ps(f):
        d = ps[f]["dmean"]
        ds = ps[f]["dstd"]
        if not d:
            return dict(n=0, med=np.nan, iqr=np.nan, med_ds=np.nan, frac=np.nan)
        d = np.array(d); ds = np.array(ds)
        q1, q3 = np.percentile(d, [25, 75])
        return dict(n=len(d), med=np.median(d), iqr=q3 - q1,
                    med_ds=np.median(ds), frac=float(np.mean(np.abs(d) > 0.1)))

    def r(x, n=4):
        return "nan" if (x is None or (isinstance(x, float) and not np.isfinite(x))) else f"{x:.{n}f}"

    lines = []
    lines.append("# v3 特徵分佈：Train vs Test — pooled vs 逐標的\n")
    lines.append(f"- 宇宙：{processed} 檔（manifest {len(syms)}，skip {skipped}）")
    lines.append(f"- processor=v3，normalize=zscore（rolling window=max(window_sizes)=100），clip=hard[-3,3]")
    lines.append(f"- split：train_end={TRAIN_END.date()}（Train: Date<te；Test: Date>=te）")
    lines.append(f"- 特徵集：full_109={len(feats)}；stable_49={len(subset_49)}")
    lines.append("- **pooled**：所有標的所有 bar 合併後單一 Train dist vs Test dist（含組成漂移：IPO 左截斷/倖存者）")
    lines.append("- **逐標的**：每檔各自算 Train/Test 再跨標的彙總（med/IQR），隔離 within-name 時間漂移")
    lines.append("- **raw?**：Y = 該特徵不做 z-score（RSI_/BB_Position_/BB_Width_/Regime_，保留原生區間）；N = z-score 後理論上 mean≈0、界於 [-3,3]\n")

    for setname, flist in sets.items():
        idxs = [feats.index(f) for f in flist]
        # summary
        dpool = np.array([pe["mean"][i] - pt["mean"][i] for i in idxs])
        dps = np.array([agg_ps(feats[i])["med"] for i in idxs])
        lines.append(f"\n## {setname}（{len(flist)} 特徵）\n")
        lines.append(f"- 彙總 |Δmean|：pooled 平均 {np.nanmean(np.abs(dpool)):.4f}、逐標的中位漂移平均 {np.nanmean(np.abs(dps)):.4f}")
        lines.append(f"- pooled Δmean 與逐標的中位 Δmean 之差（組成漂移代理）平均絕對值 {np.nanmean(np.abs(dpool - dps)):.4f}\n")

        # Table 1 pooled Train vs Test
        lines.append("### 表1 — Pooled：Train vs Test（mean/std/range）\n")
        lines.append("| feature | raw? | Tr_mean | Te_mean | Δmean | Tr_std | Te_std | Tr_[min,p50,max] | Te_[min,p50,max] |")
        lines.append("|---|:--:|--:|--:|--:|--:|--:|--:|--:|")
        rows1 = sorted(idxs, key=lambda i: -abs(pe["mean"][i] - pt["mean"][i]))
        for i in rows1:
            f = feats[i]
            lines.append(
                f"| {f} | {'Y' if is_raw(f) else 'N'} | {r(pt['mean'][i])} | {r(pe['mean'][i])} | "
                f"{r(pe['mean'][i]-pt['mean'][i])} | {r(pt['std'][i])} | {r(pe['std'][i])} | "
                f"[{r(pt['min'][i],2)}, {r(pt['p50'][i],2)}, {r(pt['max'][i],2)}] | "
                f"[{r(pe['min'][i],2)}, {r(pe['p50'][i],2)}, {r(pe['max'][i],2)}] |")

        # Table 2 per-symbol
        lines.append("\n### 表2 — 逐標的 within-name 漂移（跨標的彙總）\n")
        lines.append("| feature | raw? | n_sym | med_Δmean | IQR_Δmean | med_Δstd | %\\|Δmean\\|>0.1 |")
        lines.append("|---|:--:|--:|--:|--:|--:|--:|")
        rows2 = sorted(idxs, key=lambda i: -abs(agg_ps(feats[i])["med"]) if np.isfinite(agg_ps(feats[i])["med"]) else 0)
        for i in rows2:
            f = feats[i]; a = agg_ps(f)
            lines.append(f"| {f} | {'Y' if is_raw(f) else 'N'} | {a['n']} | {r(a['med'])} | {r(a['iqr'])} | {r(a['med_ds'])} | {r(a['frac'],3)} |")

        # Table 3 attribution
        lines.append("\n### 表3 — 歸因：Pooled Δmean vs 逐標的中位 Δmean（gap = 組成漂移代理）\n")
        lines.append("| feature | raw? | Δmean_pooled | med_Δmean_逐標的 | gap(pooled−逐標的) |")
        lines.append("|---|:--:|--:|--:|--:|")
        rows3 = sorted(idxs, key=lambda i: -abs((pe["mean"][i]-pt["mean"][i]) - (agg_ps(feats[i])["med"] if np.isfinite(agg_ps(feats[i])["med"]) else 0)))
        for i in rows3:
            f = feats[i]; a = agg_ps(f)
            dp = pe["mean"][i] - pt["mean"][i]
            gap = dp - (a["med"] if np.isfinite(a["med"]) else 0)
            lines.append(f"| {f} | {'Y' if is_raw(f) else 'N'} | {r(dp)} | {r(a['med'])} | {r(gap)} |")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
