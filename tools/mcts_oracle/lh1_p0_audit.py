"""label_hygiene1 P0 -- reconciliation gate (runs before ANY analysis).

Per spec: recompute `he` d1W60 x n in {2,3,5,8} x kappa in {30,40,50} x F1-F4 x
{train, valid} from the S5/6b primitives and reconcile bit-for-bit against
  (i)   the cached S5 base columns  (Datas/s5_labels[_ext]_*),
  (ii)  the cached 6b teaching paths (Datas/s6b_labels[_ext]_*),
  (iii) the frozen count TSVs        (stage6b_label_stats[_ext].tsv).
Plus the frozen construct asserts (R >= B - 1e-9, MAE <= kappa*R + 1e-12, len >= L_min)
re-verified over every good segment.  Any mismatch => STOP, do not analyse.

Also inventories per-segment wall-clock availability and states the 1-min alignment protocol.

Run (repo root):  uv run --active python tools/mcts_oracle/lh1_p0_audit.py
Out: autoresearch/label_hygiene1/reports/lh1_p0_audit.md (+ lh1_p0_*.tsv)
     Datas/lh1_geo_{fold}_{split}.parquet  (per-trigger geometry cache for P1-P3)
"""
from __future__ import annotations

import sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.lh1_common import (                                   # noqa: E402
    DELTA, EXIT, FOLDS, KAPPAS, L_MIN, N_LIST, REP, SPLITS, SRCS, W5,
    arm_name, barrier, classify_geo, demo_geometry, label_array, load_fold,
    load_frozen_stats, md, rule_geometry, rule_trigs, s5_base, stat_row, write_md, write_tsv)

DATAS = ROOT / "Datas"


def cached_col(kind: str, fold: str, split: str, ext: bool, col: str):
    """One column of a cached label parquet, or None when the file/column is absent."""
    p = DATAS / f"{kind}{'_ext' if ext else ''}_{fold}_{split}_d{DELTA}.parquet"
    if not p.exists():
        return None
    try:
        return pd.read_parquet(p, columns=[col])[col].to_numpy(np.int8)
    except (KeyError, ValueError):
        return None


def audit_fold(fold, split, recon_s5, recon_lab, stats, viol, geo_out):
    ts, r, S = load_fold(fold, split)
    n_grid = len(ts)
    for src in SRCS:
        trigs = None if src == "demo" else rule_trigs(ts, r, src, n_grid, key=(fold, split))
        for n_mult in N_LIST:
            B = barrier(n_mult)
            if src == "demo":
                base = s5_base(r, n_mult)
                for ext in (False, True):
                    cc = cached_col("s5_labels", fold, split, ext, f"{EXIT}_{W5}_n{n_mult}")
                    if cc is not None:
                        recon_s5.append(dict(fold=fold, split=split, n=n_mult,
                                             cache="ext" if ext else "frozen",
                                             bitwise_equal=bool(len(cc) == len(base)
                                                                and (cc == base).all())))
                geo0 = demo_geometry(base, S)
            for ktag in KAPPAS:
                kappa = ktag / 100.0
                if src == "demo":
                    geo = classify_geo(geo0, B, kappa)
                else:
                    geo = rule_geometry(trigs, S, n_grid, B, kappa)
                lab = label_array(geo, n_grid, demo=(src == "demo"))
                col = f"{src}_{EXIT}_n{n_mult}_c{ktag}"
                for ext in (False, True):
                    cc = cached_col("s6b_labels", fold, split, ext, col)
                    if cc is not None:
                        recon_lab.append(dict(fold=fold, split=split, arm=col,
                                              cache="ext" if ext else "frozen",
                                              n_diff=int((cc != lab).sum()),
                                              bitwise_equal=bool((cc == lab).all())))
                stats.append(stat_row(geo, fold=fold, split=split, delta=DELTA,
                                      arm=arm_name(src, n_mult, ktag)))
                g = geo[geo.vio == 0]
                viol.append(dict(
                    fold=fold, split=split, arm=arm_name(src, n_mult, ktag), n_good=len(g),
                    v_cost=int((g.R < B - 1e-9).sum()),
                    v_mae=int((g.mae > kappa * g.R + 1e-12).sum()),
                    v_short=int(((g.e - g.s) < L_MIN).sum()),
                    span_act0=float((lab == 3).mean()), span_teach=float((np.abs(lab) == 1).mean()),
                    span_flat=float((lab == 0).mean())))
                geo_out.append(geo.assign(fold=fold, split=split, src=src, n=n_mult,
                                          kappa=ktag,
                                          ts_start=ts[geo.s.to_numpy()],
                                          ts_end=ts[np.minimum(geo.e.to_numpy(), n_grid - 1)]))
    return n_grid, ts


def main():
    recon_s5, recon_lab, stats, viol, geo_out, cover = [], [], [], [], [], []
    for fold in FOLDS:
        for split in SPLITS:
            t0 = time.time()
            n_grid, ts = audit_fold(fold, split, recon_s5, recon_lab, stats, viol, geo_out)
            cover.append(dict(fold=fold, split=split, n_grid=n_grid,
                              ts_min=str(pd.Timestamp(ts[0])), ts_max=str(pd.Timestamp(ts[-1]))))
            print(f"  {fold}/{split}: {n_grid} grids ({time.time() - t0:.0f}s)", flush=True)

    rs5 = pd.DataFrame(recon_s5).drop_duplicates()
    rlab = pd.DataFrame(recon_lab)
    st = pd.DataFrame(stats)
    vi = pd.DataFrame(viol)

    # (iii) frozen count TSVs
    fz = load_frozen_stats()
    fz = fz[(fz.delta == DELTA)]
    key = ["fold", "split", "delta", "arm"]
    cnt = ["n_trig", "n_good", "n_bad_cost", "n_bad_mae", "n_bad_short"]
    m = fz.merge(st, on=key, suffixes=("_frozen", "_lh1"))
    for c in cnt:
        m[f"d_{c}"] = m[f"{c}_frozen"].astype(int) - m[f"{c}_lh1"].astype(int)
    bad = np.logical_or.reduce([m[f"d_{c}"].ne(0).to_numpy() for c in cnt])
    mism = m[bad]
    if len(mism):
        write_tsv(mism, REP / "lh1_p0_mismatch.tsv")

    gate = dict(
        s5_base_bitwise=bool(rs5.bitwise_equal.all()) if len(rs5) else False,
        s5_base_cols=len(rs5),
        label_bitwise=bool(rlab.bitwise_equal.all()) if len(rlab) else False,
        label_cols=len(rlab),
        stats_rows_matched=len(m), stats_mismatched=len(mism),
        construct_violations=int(vi[["v_cost", "v_mae", "v_short"]].to_numpy().sum()),
        good_segments=int(vi.n_good.sum()))
    gate["PASS"] = bool(gate["s5_base_bitwise"] and gate["label_bitwise"]
                        and gate["stats_mismatched"] == 0
                        and gate["construct_violations"] == 0
                        and gate["stats_rows_matched"] > 0 and gate["label_cols"] > 0)

    write_tsv(rs5, REP / "lh1_p0_recon_s5.tsv")
    write_tsv(rlab, REP / "lh1_p0_recon_labels.tsv")
    write_tsv(st, REP / "lh1_p0_stats.tsv")
    write_tsv(vi, REP / "lh1_p0_construct.tsv")
    write_tsv(pd.DataFrame([gate]), REP / "lh1_p0_gate.tsv")
    write_tsv(pd.DataFrame(cover), REP / "lh1_p0_coverage.tsv")

    geo = pd.concat(geo_out, ignore_index=True)
    geo.to_parquet(DATAS / "lh1_geo_all.parquet", index=False)
    print(f"  -> Datas/lh1_geo_all.parquet ({len(geo)} rows)", flush=True)

    out = ["# lh1 P0 — 對帳 gate（分析前的硬性前置）", "",
           "> `he` d1W60 × n ∈ {2,3,5,8} × κ ∈ {30,40,50} × 4 進場源 × F1–F4 × {train,valid}，"
           "由 S5/6b 原語**獨立重算**（不讀 cache 當輸入），再與三處凍結資產逐 bit 對帳。", "",
           "## Gate 判定", "", md(pd.DataFrame([gate]).T.reset_index()
                                  .rename(columns={"index": "item", 0: "value"})), "",
           f"**判定：{'PASS' if gate['PASS'] else 'FAIL — 停工修復'}**", "",
           "## (i) S5 base 逐 bit（`Datas/s5_labels[_ext]_*` 欄 `he_W60_n*`）", "",
           md(rs5.groupby(["cache", "n"]).bitwise_equal.agg(["size", "sum"]).reset_index()
              .rename(columns={"size": "cols", "sum": "equal"})), "",
           "## (ii) 6b 教材路徑逐 bit（`Datas/s6b_labels[_ext]_*`）", "",
           md(rlab.groupby("cache").agg(cols=("bitwise_equal", "size"),
                                        equal=("bitwise_equal", "sum"),
                                        max_bar_diff=("n_diff", "max")).reset_index()), "",
           "## (iii) 凍結計數 TSV（`stage6b_label_stats[_ext].tsv`）", "",
           f"對上 **{len(m)}** 列（依 fold×split×delta×arm），"
           f"五個計數欄不符 **{len(mism)}** 列。", "",
           "## 構造 assert（每個 good 段全量重驗）", "",
           md(vi[["v_cost", "v_mae", "v_short", "n_good"]].sum().to_frame("total")
              .reset_index().rename(columns={"index": "check"})), "",
           "## 逐段時戳可得性與 1-min 對齊協定", "",
           "- `Datas/s6b_trigs[_ext]_*` 欄位 = `(col, s, e, v, good, vio)`——**只有決策格索引，"
           "沒有 wall-clock，也沒有 R / MAE**。故本輪自行重算幾何並附時戳。",
           "- 對齊協定：d1 決策格 ⇔ 1-min bar 一對一（`block_reduce(delta=1)` 恆等），"
           "格索引 `s` 的 wall-clock = `load_universe_ts` 的 `ts[s]`（tz-naive UTC，宇宙"
           "已 gap-zeroed，**索引連續但 wall-clock 可有缺口**）。段結束時戳取 `ts[min(e, n-1)]`。",
           "- 雙時鐘：UTC 直接取 hour；NY 為 `tz_localize('UTC').tz_convert('America/New_York')`。",
           "- 產物 `Datas/lh1_geo_all.parquet` = 逐觸發 (s, e, v, R, mae, vio, ts_start, ts_end)"
           " × (fold, split, src, n, κ)，P1–P3 全部消費此表。", "",
           "## 資料窗（frozen 紅線檢查）", "", md(pd.DataFrame(cover)), ""]
    write_md(out, REP / "lh1_p0_audit.md")
    print("GATE:", "PASS" if gate["PASS"] else "FAIL", gate, flush=True)
    return 0 if gate["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
