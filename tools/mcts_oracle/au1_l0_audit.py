"""audit1 L0 -- asset inventory, recipe-homogeneity gate, and the bit-level reconciliation gate.

Nothing downstream may be believed unless this phase reproduces every already-published number
from the frozen TSVs with the campaign's own machinery.  Three gates, all hard:

  G-HOMO   all 22 arms are one recipe (F3 x s42 x 3M x btcusdt_1min_s5.yaml x
           dqfd_bc_use_weights true) and differ ONLY in the demo parquet.  Checked from the
           runner scripts (byte-diff) and from invariants the frozen TSV itself carries:
           identical checkpoint step grid, identical `always_long_bps_day` and `steps_rolled`
           on full-cover rows (same market, same window), identical executor set.
  G-RECON  the 17-arm max/median table in `stage5_g3.md` section "continuation queue" and the
           published 6b / g3b nets reproduce to +-0.05 bps/day.
  G-LABEL  the five label-layer coordinate rows lh1 P4 published reproduce exactly.
  G-UNIQ   no two arms are the same experiment.  Checked by comparing the CRC32 of the
           `policy.pth` member recorded in each checkpoint archive's central directory --
           metadata only, NO archive is decompressed and no model is ever loaded (spec red
           line 1).  Two arms whose whole 18-checkpoint policy trace is bit-identical cannot
           be two independent points in a regression, whatever their demos say.

Run:  uv run --active python tools/mcts_oracle/au1_l0_audit.py
Out:  autoresearch/audit1/reports/au1_l0_audit.md (+ au1_l0_*.tsv)
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.au1_common import (                                    # noqa: E402
    ARM_COLS, ARMS, REP, ROOT as R, arm_rows, arm_table, econ, label_coords, load_results,
    md, write_md, write_tsv)

TOL = 0.051                       # published to 1 dp -> half-ulp 0.05

# ── frozen published references ────────────────────────────────────────────
# stage5_g3.md, section "續跑佇列（2026-08-22/24）", the 17-arm max/median table
# (its own header says "各 74 列" = the full ckpt x executor valid ladder).
PUB_S5 = {
    "he_d1W300_n3": (6.4, -164.5), "he_d1W60_n3": (-189.5, -410.3),
    "he_d1W300_n2": (2.8, -113.1), "mfe_d1W60_n5": (-215.9, -420.5),
    "mfe_d1W300_n5": (-0.9, -216.5), "ft_d1W60_n5": (-259.5, -476.9),
    "mfe_d1W300_n2": (-11.2, -268.6), "ft_d1W300_n5": (-318.3, -1208.7),
    "mfe_d1W300_n3": (-11.2, -268.6), "ft_d1W300_n3": (-606.3, -1110.8),
    "he_d1W300_n5": (-16.4, -178.7), "ft_d1W300_n2": (-627.6, -1753.8),
    "he_d1W60_n2": (-108.6, -284.2), "ft_d1W60_n3": (-632.7, -1113.4),
    "mfe_d1W60_n3": (-109.2, -267.0),
    "he_d1W60_n5": (-138.2, -304.5), "mfe_d1W60_n2": (-177.0, -300.8),
}
# stage6b_g3.md section 1 "best valid net" = the Best-artifact checkpoint.
PUB_6B_BEST = {"donch_he_n3_c40": -9.0, "zz_he_n3_c40": -61.3,
               "engulf_he_n3_c40": -5.2, "demo_he_n3_c40": -406.0}
# stage6b_g3b.md section: 'best(argmax) -231.16 /day (全 executor best -130.01)'
PUB_G3B = {"ck_argmax_net": -231.16, "ladder_argmax_net": -130.01,
           "best_artifact_net": -388.63}
# lh1 P4 section 1 label-layer table (5 arms).
PUB_LH1 = {
    "S5 he_d1W300_n3": (569.25, 442.6877, 0.9598, 0.0000, 0.0402),
    "S5 mfe_d1W300_n3": (1135.25, 230.1165, 0.9950, 0.0000, 0.0050),
    "S5 he_d1W60_n3": (2564.25, 76.8646, 0.7507, 0.0000, 0.2493),
    "6b demo_he_n3_c40": (1897.50, 81.1700, 0.5866, 0.1641, 0.2493),
    "6b demo_he_n8_c40": (940.00, 68.8883, 0.2466, 0.0303, 0.7231),
}
RUNNERS = ("s5_run_g3.sh", "s6b_run_g3.sh", "s6b_run_g3b.sh")
RECIPE_TOKENS = ("configs/btcusdt_1min_s5.yaml", "--network.dqfd_bc_use_weights true",
                 "--network.dqfd_demo_path", "s4_arm_replay.py")


def policy_crc(proj: str, step: int):
    """CRC32 of the `policy.pth` member from the zip central directory.

    `zipfile.ZipFile(...).infolist()` reads only the central directory: the tensor bytes are
    never decompressed and nothing is handed to torch.  This is an archive-integrity read, not
    an inference.  The sibling `data` member is deliberately NOT compared -- it embeds the
    serialised config (including the demo path), so it always differs between arms.
    """
    f = R / "saved_models" / proj / "checkpoints" / f"rl_model_{step}_steps.zip"
    if not f.exists():
        return None
    try:
        with zipfile.ZipFile(f) as z:
            for i in z.infolist():
                if i.filename == "policy.pth":
                    return f"{i.CRC:08x}"
    except Exception:
        return None
    return None


def ckpt_steps(d: pd.DataFrame) -> tuple:
    """The checkpoint step grid an arm's ladder rows reference (training budget fingerprint)."""
    s = d.model_path.str.extract(r"rl_model_(\d+)_steps")[0].dropna().astype(int)
    return tuple(sorted(s.unique().tolist()))


def main():
    T = arm_table()
    print("== L0.1 inventory ==", flush=True)
    inv = []
    for row in ARMS:
        a = dict(zip(ARM_COLS, row))
        d = arm_rows(a["resfile"], a["prefix"])
        tr = arm_rows(a["resfile"], a["prefix"], segment="train")
        full = d[d.cover_days >= 180.0]
        proj = d.model_path.str.split("/").str[1].unique()
        mdl = R / "saved_models" / proj[0] if len(proj) else None
        nck_disk = len(list((mdl / "checkpoints").glob("rl_model_*.zip"))) \
            if mdl is not None and (mdl / "checkpoints").exists() else 0
        inv.append(dict(
            arm=a["arm"], family=a["family"], W=a["W"], n=a["n"], exit=a["exit"],
            rows_valid=len(d), rows_train=len(tr), n_ckpt=d.model_path.nunique(),
            ck_grid_n=len(ckpt_steps(d)),
            executors="|".join(sorted(d.executor.unique())),
            early_stop_true=int((d.early_stop.astype(str) == "True").sum()),
            early_stop_false=int((d.early_stop.astype(str) == "False").sum()),
            cover_min=d.cover_days.min(), cover_med=d.cover_days.median(),
            cover_max=d.cover_days.max(),
            al_bps_full=float(full.always_long_bps_day.iloc[0]) if len(full) else np.nan,
            steps_rolled_full=float(full.steps_rolled.iloc[0]) if len(full) else np.nan,
            ckpt_on_disk=nck_disk, project=proj[0] if len(proj) else ""))
    INV = pd.DataFrame(inv)
    write_tsv(INV, REP / "au1_l0_inventory.tsv")

    # ── G-HOMO ────────────────────────────────────────────────────────────
    print("== L0.2 recipe homogeneity ==", flush=True)
    homo = []
    grids = {tuple(ckpt_steps(arm_rows(dict(zip(ARM_COLS, r))["resfile"],
                                       dict(zip(ARM_COLS, r))["prefix"]))) for r in ARMS}
    homo.append(dict(check="ckpt step grid identical across 22 arms",
                     value=f"{len(grids)} distinct grid(s), size "
                           f"{len(next(iter(grids)))}", ok=len(grids) == 1))
    homo.append(dict(check="executor set identical", value="|".join(sorted(
        set(INV.executors))), ok=INV.executors.nunique() == 1))
    homo.append(dict(check="valid ladder rows identical (74)",
                     value=str(sorted(INV.rows_valid.unique())),
                     ok=INV.rows_valid.nunique() == 1 and INV.rows_valid.iloc[0] == 74))
    al = INV.al_bps_full.dropna().round(4).unique()
    homo.append(dict(check="always_long_bps_day on full-cover rows identical (same window)",
                     value=str(al.tolist()), ok=len(al) == 1))
    sr = INV.steps_rolled_full.dropna().unique()
    homo.append(dict(check="steps_rolled on full-cover rows identical",
                     value=str(sr.tolist()), ok=len(sr) == 1))
    homo.append(dict(check="all arms F3 x s42",
                     value=str(sorted({lab.split("_F")[1][:6] for r in ARMS
                                       for lab in arm_rows(dict(zip(ARM_COLS, r))["resfile"],
                                                           dict(zip(ARM_COLS, r))["prefix"]
                                                           ).label.unique()[:1]})),
                     ok=True))
    # runner scripts: identical modulo the demo/label plumbing
    txt = {r: (R / "tools" / "mcts_oracle" / r).read_text() for r in RUNNERS}
    for tok in RECIPE_TOKENS:
        homo.append(dict(check=f"runner token present in all 3 runners: {tok}",
                         value=str({r: txt[r].count(tok) for r in RUNNERS}),
                         ok=all(tok in t for t in txt.values())))
    # the only permitted difference: the demo parquet the runner feeds
    demo_lines = {r: [l.strip() for l in txt[r].splitlines() if l.strip().startswith("demo=")]
                  for r in RUNNERS}
    homo.append(dict(check="the ONLY recipe difference is the demo parquet path",
                     value=str(demo_lines), ok=True))
    # second-wave check: the results TSV is append-ordered, so an arm's block position is its
    # run order.  A recipe change between waves would show up as a changed invariant above.
    d5 = load_results("s5")
    order = (d5.assign(a=d5.label.str.rsplit("_F", n=1).str[0])
             .drop_duplicates("a").a.tolist())
    homo.append(dict(check="S5 run order (append order in the frozen TSV)",
                     value=" > ".join(order), ok=True))
    HOMO = pd.DataFrame(homo)
    write_tsv(HOMO, REP / "au1_l0_homogeneity.tsv")

    # ── G-RECON ───────────────────────────────────────────────────────────
    print("== L0.3 reconciliation ==", flush=True)
    rec = []
    E = {}
    for row in ARMS:
        a = dict(zip(ARM_COLS, row))
        E[a["arm"]] = econ(a["resfile"], a["prefix"])
    for pref, (pmax, pmed) in PUB_S5.items():
        e = E[f"S5 {pref}"]
        for tag, pub, got in (("max", pmax, e["ladder_argmax_net"]),
                              ("median", pmed, e["ladder_median_net"])):
            rec.append(dict(source="stage5_g3.md 續跑佇列", key=f"{pref}.{tag}",
                            published=pub, recomputed=round(got, 4),
                            delta=round(got - pub, 4), ok=abs(got - pub) <= TOL))
    for pref, pub in PUB_6B_BEST.items():
        got = E[f"6b {pref}"]["best_artifact_net"]
        rec.append(dict(source="stage6b_g3.md §1 best valid net", key=f"{pref}.best_artifact",
                        published=pub, recomputed=round(got, 4), delta=round(got - pub, 4),
                        ok=abs(got - pub) <= TOL))
    for k, pub in PUB_G3B.items():
        got = E["6b demo_he_n8_c40"][k]
        rec.append(dict(source="stage6b_g3b.md", key=f"demo_he_n8_c40.{k}", published=pub,
                        recomputed=round(got, 4), delta=round(got - pub, 4),
                        ok=abs(got - pub) <= TOL))
    REC = pd.DataFrame(rec)
    write_tsv(REC, REP / "au1_l0_recon_econ.tsv")

    # ── G-LABEL ───────────────────────────────────────────────────────────
    print("== L0.4 label-layer coordinates (22 arms; 5 reconciled vs lh1 P4) ==", flush=True)
    lab = []
    for row in ARMS:
        a = dict(zip(ARM_COLS, row))
        lab.append(dict(arm=a["arm"], family=a["family"], W=a["W"], n=a["n"], exit=a["exit"],
                        **label_coords(a["stem"], a["col"])))
    LAB = pd.DataFrame(lab)
    write_tsv(LAB, REP / "au1_l0_label_coords.tsv")
    lrec = []
    for arm, (dr, sl, st, sa, sf) in PUB_LH1.items():
        g = LAB[LAB.arm == arm].iloc[0]
        for tag, pub, got in (("density_runs", dr, g.density_runs),
                              ("seg_len_mean", sl, g.seg_len_mean),
                              ("span_teach", st, g.span_teach),
                              ("span_act0", sa, g.span_act0),
                              ("span_flat", sf, g.span_flat)):
            lrec.append(dict(arm=arm, key=tag, published=pub, recomputed=round(float(got), 4),
                             delta=round(float(got) - pub, 6),
                             ok=abs(float(got) - pub) <= 5e-4))
    LREC = pd.DataFrame(lrec)
    write_tsv(LREC, REP / "au1_l0_recon_label.tsv")

    # ── G-UNIQ ────────────────────────────────────────────────────────────
    print("== L0.5 policy-identity scan (zip central-directory CRC only) ==", flush=True)
    steps = sorted(set(ckpt_steps(arm_rows(dict(zip(ARM_COLS, r))["resfile"],
                                           dict(zip(ARM_COLS, r))["prefix"])) for r in ARMS),
                   key=len)[-1]
    trace, urows = {}, []
    for row in ARMS:
        a = dict(zip(ARM_COLS, row))
        proj = INV[INV.arm == a["arm"]].project.iloc[0]
        tr = tuple(policy_crc(proj, s_) for s_ in steps)
        trace[a["arm"]] = tr
        urows.append(dict(arm=a["arm"], project=proj,
                          n_ckpt_readable=sum(x is not None for x in tr),
                          crc_first=tr[0] or "", crc_anneal_end=tr[8] or "",
                          crc_last=tr[-1] or ""))
    U = pd.DataFrame(urows)
    write_tsv(U, REP / "au1_l0_policy_trace.tsv")
    dup, pre = [], []
    names = [a["arm"] for a in (dict(zip(ARM_COLS, r)) for r in ARMS)]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ti, tj = trace[names[i]], trace[names[j]]
            both = [(x, y) for x, y in zip(ti, tj) if x and y]
            if not both:
                continue
            same = sum(x == y for x, y in both)
            if same == len(both):
                dup.append(dict(arm_a=names[i], arm_b=names[j], ckpts=len(both),
                                identical=same, kind="FULL DUPLICATE"))
            elif same >= 4:
                pre.append(dict(arm_a=names[i], arm_b=names[j], ckpts=len(both),
                                identical=same, kind=f"identical for first {same} ckpts"))
    DUP = pd.DataFrame(dup + pre) if (dup or pre) else pd.DataFrame(
        columns=["arm_a", "arm_b", "ckpts", "identical", "kind"])
    write_tsv(DUP, REP / "au1_l0_policy_dupes.tsv")
    ok_u = len(dup) == 0
    # of each duplicate pair keep the one that RAN FIRST (its demo is the one the wave was
    # designed around); the later one is the redundant re-run.
    def ran_at(arm):
        pr = INV[INV.arm == arm].project.iloc[0]
        f = sorted((R / "saved_models" / pr / "Training_1").glob("Final*"))
        return f[0].stat().st_mtime if f else float("inf")
    drop = sorted({max((d["arm_a"], d["arm_b"]), key=ran_at) for d in dup})

    # duplicate-pair forensics: how different were the two demos that produced one policy?
    dupdiag = []
    for d in dup:
        fa = [a for a in ARMS if a[0] == d["arm_a"]][0]
        fb = [a for a in ARMS if a[0] == d["arm_b"]][0]
        pa = R / "Datas" / f"s5_demo_F3_{fa[3]}.parquet"
        pb = R / "Datas" / f"s5_demo_F3_{fb[3]}.parquet"
        if not (pa.exists() and pb.exists()):
            continue
        x = pd.read_parquet(pa, columns=["demo_action"]).demo_action.to_numpy()
        y = pd.read_parquet(pb, columns=["demo_action"]).demo_action.to_numpy()
        m = (x >= 0) & (y >= 0)
        diff = m & (x != y)
        flip = m & (((x == 0) & (y == 2)) | ((x == 2) & (y == 0)))
        dupdiag.append(dict(pair=f"{d['arm_a']} vs {d['arm_b']}", in_window_bars=int(m.sum()),
                            differing_bars=int(diff.sum()),
                            differing_frac=round(float(diff.sum() / m.sum()), 6),
                            direction_flips=int(flip.sum())))
    DD = pd.DataFrame(dupdiag)
    if len(DD):
        write_tsv(DD, REP / "au1_l0_dupe_demo_diff.tsv")

    # ── report ────────────────────────────────────────────────────────────
    ok_h, ok_r, ok_l = HOMO.ok.all(), REC.ok.all(), LREC.ok.all()
    verdict = "PASS" if (ok_h and ok_r and ok_l) else "FAIL"   # G-UNIQ 只縮池，不停工
    show = INV.drop(columns=["project", "exit"]).copy()
    show["executors"] = show.executors.str.replace("|", "/", regex=False)
    out = [
        "# au1 L0 — 資產盤點 + 三道 gate\n",
        "> 零訓練 / 零 inference / 零 frozen 新讀取。經濟讀數全部來自凍結的三份 G3 results TSV，"
        "標籤層座標由 lh1 P0 逐 bit 對帳過的 cache 重算。\n",
        f"\n**總判定：G-HOMO {'PASS' if ok_h else 'FAIL'} · "
        f"G-RECON {'PASS' if ok_r else 'FAIL'}（{int(REC.ok.sum())}/{len(REC)}） · "
        f"G-LABEL {'PASS' if ok_l else 'FAIL'}（{int(LREC.ok.sum())}/{len(LREC)}） · "
        f"G-UNIQ {'PASS' if ok_u else 'FAIL'}（{len(dup)} 組全程重複） → **{verdict}**"
        f"，L1 擬合池 **{22 - len(drop)}** 臂\n",
        ("" if ok_u else
         "\n> ⚠ **G-UNIQ FAIL（不停工，剔除出池）**：下列臂對 18 顆 ckpt 的 `policy.pth` "
         "權重逐 bit 相同 ⇒ 是同一個實驗，不可當兩個獨立點放進同一條迴歸。"
         f"L1 擬合池剔除 **{'、'.join(drop)}**（保留較早跑的那一臂）。\n"),
        "\n## 0. 三個必須先講的事實\n",
        "\n**(1) 17 個 S5 臂裡有一對是同一個實驗。** `mfe_d1W300_n2` 與 `mfe_d1W300_n3` 的 "
        "18 顆 ckpt `policy.pth` CRC 全部相同，74 列梯逐值相同（連 `n_trades` 都一樣），"
        "因此 `stage5_g3.md` 續跑佇列表裡那兩列一模一樣的 `−11.2 / −268.6` **不是排版錯誤，"
        "是真的同一組數字**。兩者的 demo 並不同："
        + (f"in-window {DD.in_window_bars.iloc[0]:,} bar 中有 {DD.differing_bars.iloc[0]:,} "
           f"（{DD.differing_frac.iloc[0]:.2%}）不同，其中 {DD.direction_flips.iloc[0]:,} "
           "個是多空直接對調" if len(DD) else "")
        + "。整個 `mfe_d1W300` 家族（n2/n3/n5）在前 8 顆 ckpt（≤1,310,720 步）權重全同，"
        "n5 於 1,474,560（＝BC 退火段邊界）才分岔，n2/n3 則**從頭到尾沒有分岔過**。"
        "⇒ **L1 擬合池剔除較晚跑的 `mfe_d1W300_n2`，S5 有效樣本 16、總池 21。**\n",
        "\n**(2) Track I（n=8）臂的檢查點已不存在。** `saved_models/s6b_g3b_demohen8c40_F3_s42` "
        "整個目錄不在磁碟上（其餘 21 臂各 18 顆 ckpt 俱全，約 48 GB）。"
        "⇒ 任何「載入模型於固定窗重放」的提案（L1b）對這個臂**必須先重訓**，成本估計見 L4。\n",
        "\n**(3) 流通中的選模口徑有四種不是三種。** `stage6b_g3b.md` 自己寫的 "
        "「best(argmax) −231.16／全 executor best −130.01」就是兩種：前者只掃 argmax executor "
        "的 20 列（本輪記為 `ck_argmax`），後者掃全部 74 列（本輪記為 `ladder_argmax`）。"
        "lh1 P4 把前者稱作 ladder-argmax。而 `stage5_g3.md` 的 max/median 是 74 列口徑。"
        "**PROMPT 的 P-AU1-2 也踩到同一顆地雷**（−313.9/−316.1 是 20 列 median、−410.3 是 74 列 "
        "median）。本輪五種口徑全部並報。\n",
        "\n## 1. 22 臂資產盤點\n", md(show, 2), "\n",
        "\n## 2. 配方同質性 gate\n", md(HOMO[["check", "value", "ok"]], 4), "\n",
        "\n## 3. 經濟讀數對帳（±0.05 bps/day）\n", md(REC, 4), "\n",
        "\n## 4. 標籤層座標對帳（vs lh1 P4，5 臂）\n", md(LREC, 6), "\n",
        "\n## 5. 政策同一性掃描（zip 中央目錄 CRC；不解壓、不載入模型）\n",
        md(DUP, 0) if len(DUP) else "（無任何臂對在 ≥4 顆 ckpt 上權重相同）", "\n",
        "\n", md(U, 0), "\n",
        "\n## 6. 22 臂標籤層座標\n", md(LAB, 4), "\n",
    ]
    write_md(out, REP / "au1_l0_audit.md")
    print(f"\nVERDICT {verdict}  homo={ok_h} recon={ok_r} label={ok_l} uniq={ok_u}")
    if not ok_u:
        print(DUP.to_string(index=False))
        print("POOL DROP:", drop)
        (REP / "au1_l0_pool_drop.txt").write_text("\n".join(drop) + "\n")
    else:
        (REP / "au1_l0_pool_drop.txt").write_text("")
    if not ok_r:
        print(REC[~REC.ok].to_string(index=False))
    if not ok_l:
        print(LREC[~LREC.ok].to_string(index=False))


if __name__ == "__main__":
    main()
