"""label_hygiene1 P4 -- attribution of the 4.8x gap, and the closure semantics.

well_cap1's closure says the S5 density line interpolates to -45..-52 at 940 segments while the
6b Track I arm measured -231, and names "kappa filtering + active-0" as the cause.  P1-P3 measured
both named sides.  This phase puts every published arm into ONE label-layer coordinate system and
re-derives the economics from the frozen G3 results TSVs under a SINGLE, stated selection
convention -- because the two conventions in circulation do not agree, and the 4.8x number turns
out to depend on which one is used for which arm.

Nothing is retrained.  Economics come from the frozen
  reports/stage5_g3_results.tsv  and  reports/stage6b_g3[b]_results.tsv
and every label-layer quantity is recomputed from the caches P0 reconciled bit-for-bit.

Two selection conventions, both selected on valid, differing in exposure to L-S2-04 winner's curse:
  BEST-ARTIFACT  the checkpoint the trainer itself saved as best (label `*_best`)
  LADDER-ARGMAX  the maximum over the whole reported checkpoint x executor ladder

Run:  uv run --active python tools/mcts_oracle/lh1_p4_verdict.py
Out:  autoresearch/label_hygiene1/reports/lh1_p4_verdict.md (+ lh1_p4_*.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.mcts_oracle.lh1_common import FOLDS, REP, S6B_REP, md, write_md, write_tsv  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import runs_of                                   # noqa: E402

DATAS = ROOT / "Datas"
RES = {"s5": S6B_REP / "stage5_g3_results.tsv",
       "6b": S6B_REP / "stage6b_g3_results.tsv",
       "6bx": S6B_REP / "stage6b_g3b_results.tsv"}

# (display name, results file, label prefix, label parquet stem, column, W)
ARMS = [
    ("S5 he_d1W300_n3", "s5", "he_d1W300_n3", "s5_labels", "he_W300_n3", 300),
    ("S5 mfe_d1W300_n3", "s5", "mfe_d1W300_n3", "s5_labels", "mfe_W300_n3", 300),
    ("S5 he_d1W60_n3", "s5", "he_d1W60_n3", "s5_labels", "he_W60_n3", 60),
    ("6b demo_he_n3_c40", "6b", "demo_he_n3_c40", "s6b_labels", "demo_he_n3_c40", 60),
    ("6b demo_he_n8_c40", "6bx", "demo_he_n8_c40", "s6b_labels_ext", "demo_he_n8_c40", 60),
]


def label_stats(stem, col):
    tot = teach = act0 = nrun = 0
    lens = []
    for fold in FOLDS:
        a = pd.read_parquet(DATAS / f"{stem}_{fold}_valid_d1.parquet",
                            columns=[col])[col].to_numpy(np.int8)
        tot += len(a)
        teach += int((np.abs(a) == 1).sum())
        act0 += int((a == 3).sum())
        r = runs_of(np.where(np.abs(a) == 1, a, 0).astype(float))
        nrun += len(r)
        lens += [e - s for s, e, _ in r]
    return dict(bars=tot, span_teach=teach / tot, span_act0=act0 / tot,
                span_flat=1 - (teach + act0) / tot, density_runs=nrun / len(FOLDS),
                seg_len_mean=float(np.mean(lens)))


def econ(resfile, prefix):
    d = pd.read_csv(RES[resfile], sep="\t", keep_default_na=False)
    d = d[d.label.astype(str).str.startswith(prefix) & (d.segment == "valid")].copy()
    d["net_bps_day"] = pd.to_numeric(d.net_bps_day, errors="coerce")
    d["cover_days"] = pd.to_numeric(d.cover_days, errors="coerce")
    b = d[d.label.astype(str).str.endswith("_best") & (d.executor == "argmax")]
    la = d[d.executor == "argmax"].sort_values("net_bps_day").iloc[-1]
    lall = d.sort_values("net_bps_day").iloc[-1]
    out = dict(n_rows=len(d),
               ladder_argmax_net=float(la.net_bps_day), ladder_argmax_ck=str(la.label),
               ladder_argmax_stop=str(la.early_stop), ladder_argmax_cover=float(la.cover_days),
               ladder_any_net=float(lall.net_bps_day), ladder_any_exec=str(lall.executor),
               median_argmax_net=float(d[d.executor == "argmax"].net_bps_day.median()))
    if len(b):
        out.update(best_artifact_net=float(b.net_bps_day.iloc[0]),
                   best_artifact_stop=str(b.early_stop.iloc[0]),
                   best_artifact_cover=float(b.cover_days.iloc[0]))
    else:
        out.update(best_artifact_net=np.nan, best_artifact_stop="",
                   best_artifact_cover=np.nan)
    return out


def main():
    rows = []
    for name, rf, pref, stem, col, w in ARMS:
        rows.append(dict(arm=name, W=w, **label_stats(stem, col), **econ(rf, pref)))
    T = pd.DataFrame(rows)
    for tag in ("best_artifact", "ladder_argmax", "median_argmax"):
        T[f"per1000seg_{tag}"] = 1000 * T[f"{tag}_net"] / T.density_runs
    write_tsv(T, REP / "lh1_p4_arms.tsv")

    def cv(x):
        x = np.asarray(x, float)
        return float(np.std(x) / abs(np.mean(x)))

    s5m, sixm = T.arm.str.startswith("S5"), T.arm.str.startswith("6b")
    w60 = T.W == 60
    # frozen interpolation reproduced: linear in density through the two W300 anchors
    a1, a2 = T[T.arm.str.contains("W300")].iloc[0], T[T.arm.str.contains("W300")].iloc[1]
    for tag in ("best_artifact", "ladder_argmax"):
        pass
    d940 = 940.0

    def interp(tag):
        x1, y1 = a1.density_runs, a1[f"{tag}_net"]
        x2, y2 = a2.density_runs, a2[f"{tag}_net"]
        return y1 + (y2 - y1) * (d940 - x1) / (x2 - x1)

    same_w = T[w60 & s5m].iloc[0]
    TAGS = ("best_artifact", "ladder_argmax", "median_argmax")
    pred_sameW = {t: same_w[f"per1000seg_{t}"] * d940 / 1000 for t in TAGS}
    meas = {t: T[T.arm == "6b demo_he_n8_c40"][f"{t}_net"].iloc[0] for t in TAGS}
    # the "other four arms" line: per-1000-segment cost averaged over every arm but Track I
    oth = {t: float(T[T.arm != "6b demo_he_n8_c40"][f"per1000seg_{t}"].mean()) for t in TAGS}
    othcv = {t: cv(T[T.arm != "6b demo_he_n8_c40"][f"per1000seg_{t}"]) for t in TAGS}
    NICE = {"best_artifact": "Best-artifact", "ladder_argmax": "ladder-argmax",
            "median_argmax": "median(argmax 梯)"}

    cols_lab = ["arm", "W", "density_runs", "seg_len_mean", "span_teach", "span_act0",
                "span_flat"]
    cols_eco = ["arm", "best_artifact_net", "best_artifact_stop", "best_artifact_cover",
                "ladder_argmax_net", "ladder_argmax_stop", "ladder_argmax_cover",
                "median_argmax_net"]
    cols_per = ["arm", "density_runs", "per1000seg_best_artifact",
                "per1000seg_ladder_argmax", "per1000seg_median_argmax"]

    out = [
        "# lh1 P4 — 4.8× 落差的歸因分解與收口語意", "",
        "> 標籤層座標由 P0 逐 bit 對帳過的 cache 重算；經濟讀數由凍結的 "
        "`stage5_g3_results.tsv` / `stage6b_g3[b]_results.tsv` 重讀。**零訓練、零 frozen 讀取。**", "",
        "## 0. 先修一個口徑問題：4.8× 是兩個不同選模口徑拼出來的", "",
        "流通中有兩個「best valid net」：**Best-artifact**（訓練器自存的 `*_best` "
        "檢查點）與 **ladder-argmax**（整條 ckpt × executor 梯的最大值）。兩者都是在 valid "
        "上選，只是暴露於 L-S2-04 winner's curse 的程度不同。", "",
        md(T[cols_eco], 2), "",
        f"- `stage6b_g3.md` 的 n=3 錨臂「best valid net −406.0」＝ **Best-artifact**"
        f"（該表自己的 ckpt 帶欄寫 −63.8~−483，相位表寫 退火段 best −63.8）。",
        f"- `stage6b_g3b.md` 的 n=8「best valid net −231.16」＝ **ladder-argmax**"
        f"（該臂的 Best-artifact 是 "
        f"{T[T.arm=='6b demo_he_n8_c40'].best_artifact_net.iloc[0]:.2f}）。",
        "- **單變因對照表把兩個口徑混用了。** 用同一個口徑重算 n:3→8：",
        "",
        "| 口徑 | n=3 | n=8 | 變化 |", "|---|---|---|---|",
        f"| Best-artifact | {T[sixm & (T.W==60)].best_artifact_net.iloc[0]:.1f} | "
        f"{T[T.arm=='6b demo_he_n8_c40'].best_artifact_net.iloc[0]:.1f} | "
        f"**幾乎不變（n=8 少虧 "
        f"{100*(1 - T[T.arm=='6b demo_he_n8_c40'].best_artifact_net.iloc[0] / T[sixm & (T.W==60)].best_artifact_net.iloc[0]):.1f} %）** |",
        f"| ladder-argmax | {T[sixm & (T.W==60)].ladder_argmax_net.iloc[0]:.1f} | "
        f"{T[T.arm=='6b demo_he_n8_c40'].ladder_argmax_net.iloc[0]:.1f} | "
        f"**惡化 {T[T.arm=='6b demo_he_n8_c40'].ladder_argmax_net.iloc[0] / T[sixm & (T.W==60)].ladder_argmax_net.iloc[0]:.2f}×** |",
        f"| median(argmax 梯) | {T[sixm & (T.W==60)].median_argmax_net.iloc[0]:.1f} | "
        f"{T[T.arm=='6b demo_he_n8_c40'].median_argmax_net.iloc[0]:.1f} | "
        f"{T[T.arm=='6b demo_he_n8_c40'].median_argmax_net.iloc[0] / T[sixm & (T.W==60)].median_argmax_net.iloc[0]:.2f}× |",
        "",
        "**→ well_cap1 closure 的「改善 1.76×」是口徑混用的產物。**三個一致口徑沒有一個給出改善："
        "Best-artifact 少虧 4.3 %、median 多虧 0.7 %＝**幾乎不動**，ladder-argmax 是**惡化 3.6×**。"
        "1.76× 只出現在「n=3 用 Best-artifact、n=8 用 ladder-argmax」這一種拼法。"
        "P-I-3「推翻」的裁定不變（沒有落進 [−100,−25]），但**「仍優於錨臂 1.76×」必須撤回**。", "",
        "**更強的讀數**：在最不受 winner's curse 影響的 median 口徑下，"
        f"n:3→8 把密度砍半（1897.5 → 940.0）而 net 幾乎不動"
        f"（{T[sixm & (T.W==60)].median_argmax_net.iloc[0]:.1f} → "
        f"{T[T.arm=='6b demo_he_n8_c40'].median_argmax_net.iloc[0]:.1f}）"
        "→ **6b 家族內部的「經濟隨密度單調」在此不成立**：密度減半、虧損率不動，"
        "等於每段成本翻倍。L-S6B-02 寫的「1898 → 940 使 net −406 → −231，約 1.76× 改善，"
        "與活躍度同向」在一致口徑下不複現。", "",
        "**第二個口徑警告**：這些 net 是 bps/**day**，而 bankrupt 截斷使各臂的 `cover_days` "
        f"由 {T[['best_artifact_cover','ladder_argmax_cover']].min().min():.0f} 天到 "
        f"{T[['best_artifact_cover','ladder_argmax_cover']].max().max():.0f} 天不等"
        "（n=3 的 ladder-argmax 那顆是**唯一沒破產**、覆蓋整段 180 天的）。"
        "**在存活窗長度差 5 倍的前提下比較 bps/day 不是尺度不變的比較。**", "",
        "## 1. 五個臂的標籤層座標", "", md(T[cols_lab], 4), "",
        "## 2. 每千段成本（三個口徑）", "", md(T[cols_per], 1), "",
        f"- **Best-artifact 口徑下，每千段成本在家族內緊、跨家族有偏移**："
        f"S5 三臂 {', '.join(f'{v:.0f}' for v in T[s5m].per1000seg_best_artifact)}"
        f"（CV {cv(T[s5m].per1000seg_best_artifact):.2f}）vs 6b 兩臂 "
        f"{', '.join(f'{v:.0f}' for v in T[sixm].per1000seg_best_artifact)}"
        f"（CV {cv(T[sixm].per1000seg_best_artifact):.2f}）。",
        f"- **ladder-argmax 口徑下家族偏移消失**：6b n=3 的每千段 "
        f"{T[sixm & (T.W==60)].per1000seg_ladder_argmax.iloc[0]:.0f} "
        f"比同 W 的 S5 臂 {same_w.per1000seg_ladder_argmax:.0f} **更好**，"
        f"而 6b n=8 的 {T[T.arm=='6b demo_he_n8_c40'].per1000seg_ladder_argmax.iloc[0]:.0f} 更差 "
        "→ 6b 家族內部**不單調**。",
        f"- **median 口徑下，五臂中的四臂躺在同一條每千段成本線上**："
        f"{', '.join(f'{v:.0f}' for v in T[T.arm != '6b demo_he_n8_c40'].per1000seg_median_argmax)}"
        f"（平均 {oth['median_argmax']:.0f}、CV **{othcv['median_argmax']:.2f}**），"
        f"**只有 Track I 的 n=8 臂是離群值**"
        f"（{T[T.arm=='6b demo_he_n8_c40'].per1000seg_median_argmax.iloc[0]:.0f}，"
        f"{T[T.arm=='6b demo_he_n8_c40'].per1000seg_median_argmax.iloc[0]/oth['median_argmax']:.1f}×）。"
        "S5 與 6b **不是兩條平行線**——是一條線加一個離群點。",
        "- **結論：所謂「6b 家族整條曲線上移一個量級」只在 Best-artifact 口徑下成立"
        f"（該口徑其餘四臂 CV {othcv['best_artifact']:.2f}，本來就不成線）；"
        "在 ladder-argmax 與 median 口徑下都不成立。這是一個口徑相依的宣稱，不是穩健事實。**", "",
        "## 3. 內插本身跨越了 (Δ,W) 家族邊界", "",
        f"L-S5-03 用來內插的兩個錨點都是 **W=300**（平均段長 "
        f"{T[T.W==300].seg_len_mean.min():.0f}–{T[T.W==300].seg_len_mean.max():.0f} bar），"
        f"被內插的 Track I 臂是 **W=60**（{T[T.arm=='6b demo_he_n8_c40'].seg_len_mean.iloc[0]:.0f} bar）。"
        "同樣 940 段，W=300 代表約 5 倍的曝險時間——**「段數」在兩個 W 之間不是同一個量**。",
        "",
        "| 基準 | 940 段的預測值 | 實得（同口徑） | 倍數 |", "|---|---|---|---|",
        f"| W=300 兩錨內插（closure 用的） · Best-artifact | {interp('best_artifact'):.1f} | "
        f"{meas['best_artifact']:.1f} | {meas['best_artifact']/interp('best_artifact'):.2f}× |",
        f"| **同 W=60 的 S5 臂外推** · Best-artifact | {pred_sameW['best_artifact']:.1f} | "
        f"{meas['best_artifact']:.1f} | {meas['best_artifact']/pred_sameW['best_artifact']:.2f}× |",
        f"| W=300 兩錨內插 · ladder-argmax | {interp('ladder_argmax'):.1f} | "
        f"{meas['ladder_argmax']:.1f} | {meas['ladder_argmax']/interp('ladder_argmax'):.2f}× |",
        f"| **同 W=60 的 S5 臂外推** · ladder-argmax | {pred_sameW['ladder_argmax']:.1f} | "
        f"{meas['ladder_argmax']:.1f} | {meas['ladder_argmax']/pred_sameW['ladder_argmax']:.2f}× |",
        f"| **同 W=60 的 S5 臂外推** · median | {pred_sameW['median_argmax']:.1f} | "
        f"{meas['median_argmax']:.1f} | {meas['median_argmax']/pred_sameW['median_argmax']:.2f}× |",
        f"| **其餘四臂的共同每千段線** · median | {oth['median_argmax'] * d940 / 1000:.1f} | "
        f"{meas['median_argmax']:.1f} | "
        f"{meas['median_argmax']/(oth['median_argmax'] * d940 / 1000):.2f}× |",
        "",
        "**「4.8×」這個數字本身是混口徑算出來的，不能拿來跟上表任一列比。**"
        "把口徑統一、基準換成同 W 之後，Track I 臂相對於基準的**殘餘**落差是 "
        f"{meas['ladder_argmax']/pred_sameW['ladder_argmax']:.1f}×（ladder-argmax）／"
        f"{meas['median_argmax']/pred_sameW['median_argmax']:.1f}×（median）／"
        f"{meas['best_artifact']/pred_sameW['best_artifact']:.1f}×（Best-artifact）；"
        f"對上 median 口徑下四臂共同線則是 "
        f"**{meas['median_argmax']/(oth['median_argmax'] * d940 / 1000):.1f}×**。"
        "**在最有紀律的口徑（median、四臂 CV 0.08）下，真正待解釋的量是 ~2×，不是 ~5×。**", "",
        "## 4. 歸因表", "",
        "| 候選來源 | 量到的幅度 | 裁定 |", "|---|---|---|",
        "| **選模口徑混用**（Best-artifact vs ladder-argmax） | n=3 錨臂的兩個口徑差 "
        f"{abs(T[sixm & (T.W==60)].best_artifact_net.iloc[0] / T[sixm & (T.W==60)].ladder_argmax_net.iloc[0]):.1f}× |"
        " **主因之一**：4.8× 的分母與分子不同口徑 |",
        "| **內插跨 (Δ,W) 家族**（W=300 錨點 → W=60 臂） | 段長 5×；用 W=300 錨內插在 "
        f"ladder-argmax 口徑下給 {interp('ladder_argmax'):.1f}（≈0），"
        f"換同 W 基準後殘餘落差 {meas['ladder_argmax']/pred_sameW['ladder_argmax']:.1f}× | "
        "**主因之二** |",
        "| **cover_days 不等**（bankrupt 截斷 25–180 天） | 5× | "
        "**未量化的尺度污染**：bps/day 非尺度不變 |",
        "| κ 濾波（分母定義） | 同密度下最多動 5 % 的段（P2 Jaccard 0.947） | "
        "**不足以解釋**，需 ~40× 槓桿 |",
        "| active-0 教 0 | 佔 3.0 % 的 bar（n=8）／16.4 %（n=3），且隨 n **下降** | "
        "**方向相反**（P1） |",
        "| 時段 / vol regime | amp ≤ vol-matched 替身 0/3；r(good, VolHigh) ≤ 0.12 | **零**（P1/P3） |",
        "",
        "## 5. 預登記預測 P-LH1-5 對照", "", "| 預測 | 內容 | 結果 |", "|---|---|---|",
        "| **P-LH1-5** | κ 側不足以解釋 4.8×，主因在 active-0 側 | "
        "**前半成立、後半推翻**。κ 側確實不足（P2：同密度下 Jaccard 0.947＝5 % 可動幅度）；"
        "但 active-0 也不是主因（3.0 % 的 bar、隨 n 下降）。**主因是兩個儀器問題——"
        "選模口徑混用 ＋ 內插跨 (Δ,W) 家族——不是標籤定義。** "
        "spec 的分岔條件「(d) 平坦且 (a) 強共線 → Step 2 價值上升」兩個前提皆不成立。 |", "",
        "## 6. 是否構成「提請重開一個格點」的條件？", "",
        "**不構成。** 四個理由：", "",
        "1. **被指名的兩個機制都被量掉了**：κ 側在 n=8 只能動 5 % 的段，"
        "active-0 只佔 3 % 的 bar 且方向相反。",
        "2. **落差的主要成分是儀器問題，不是未探索的物理**：口徑混用 + 跨 W 內插。"
        f"修掉這兩項後殘餘 ~{meas['median_argmax']/(oth['median_argmax'] * d940 / 1000):.1f}×"
        "（median 口徑對四臂共同線），且該殘餘**只出現在 Track I 這一個臂**"
        "——是離群點診斷問題，不是「這裡藏著一個沒被試過的格點」。",
        "3. **改用一致口徑後，被指名要解釋的現象本身變了樣**："
        "ladder-argmax 口徑下 6b n=3 錨臂（−63.8、**唯一未破產**、覆蓋整段 180 天）"
        "比同 W 的 S5 臂還好——「6b 家族整條上移」不成立。要重開格點必須先確定"
        "要解釋的是哪一個現象。",
        "4. **曝險方向已被 Track I 走過**：n:3→8 就是一次 ±1 曝險減半（0.587→0.247），"
        "結果 EARLY_STOP 75/75、gate 0/75。", "",
        "> **本輪不做 Step 2，且不建議。** 若用戶仍要開，唯一有依據的形狀是"
        "**先做一次零訓練的口徑重整**（把 S5 G3 / 6b G3 / g3b 三份 results TSV 以單一選模口徑 "
        "+ 單一 cover 正規化重畫那條線），確認「要解釋的落差」是否還存在——"
        "那是報告層工作，不是新臂。", "",
        "## 7. 潔淨度（κ）軸的收口語意", "",
        "**κ 軸於 6b demo 家族收口。** 它不是一個調得動經濟的旋鈕：",
        "- 絕對效力被 n 綁死（P1：MAE 中位不隨 n 改善，只有容忍帶隨 R 漂移）；",
        "- 在 Track I 的工作點上只剩 5 % 自由度（P2）；",
        "- 挑出的 good 段與 vol regime、與時段皆近乎正交（P1/P3）"
        "→ **它是一個路徑幾何的濾網，不是一個訊號**。", "",
        "**保留的正資產（方法學）**：",
        "1. κ 定為**比例**容忍時，跨 n 的 good% 不可解讀（分母漂移）；"
        "跨 n 比潔淨度必須用絕對帶或直接報 MAE 分位數。",
        "2. **任何跨 campaign 的經濟比較，必須先聲明選模口徑**"
        "（Best-artifact / ladder-argmax / median）**與 cover 正規化**；"
        "本輪證明同一組凍結資料在兩個口徑下給出方向相反的結論。",
        "3. 密度（段數）有**兩個獨立的非單調機制**：`runs_of` 的 run 合併（ws1）"
        "與常數容忍帶下的先升後降（P2）→ 密度 gate 不是乾淨座標。", ""]
    write_md(out, REP / "lh1_p4_verdict.md")
    print(md(T[cols_eco], 2), flush=True)
    print(md(T[cols_per], 1), flush=True)
    print("other-4 line CV:", {k: round(v, 3) for k, v in othcv.items()}, flush=True)


if __name__ == "__main__":
    main()
