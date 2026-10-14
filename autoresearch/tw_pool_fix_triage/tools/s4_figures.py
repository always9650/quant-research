"""TWD-DAT-005 S4 -- final per-lesson grade table + the three standard figures, from T0 only.

This card is a calibration piece (no NAV, no folds), so two of the standard figures are swapped
(T2 report §3 states why):

    fig_delta_m.png   distribution of |Delta|/m (log x) vs the D1 bands 0.25*m and m   (for: NAV vs null band)
    fig_lessons.png   per-lesson signed Delta/m bar (T2: seed median + IQR whisker)   (for: per-fold bar)
    fig_verdict.png   D1 diagnostic: T2 separability plane | grade counts vs card expectation

Grades are taken as written by S2 (t0/s2_*.json) and S3 (t0/s3_summary.json); nothing is regraded.
L-TSM04 is one lesson: its final grade is the S3 paired X = mom20 - LightGBM (S2's mom20 leg was
provisional, s2_t1.md §1). Writes t0/s4_summary.json.

    uv run python autoresearch/tw_pool_fix_triage/tools/s4_figures.py
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
from collections import Counter

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.join(HERE, "..")
T0 = os.path.join(CAMP, "t0")
REP = os.path.join(CAMP, "reports")

GRADES = ("T0", "穩", "動搖", "翻", "不可分離", "無法重現")
# status palette (fixed); grade text is always printed beside the mark, so color never carries it alone
GCOLOR = {"T0": "#b5b5b0", "穩": "#0ca30c", "動搖": "#fab219", "翻": "#d03b3b",
          "不可分離": "#6b6b6b", "無法重現": "#b5b5b0"}
INK, MUTED, GRID, SURF = "#1f1f1f", "#6b6b6b", "#e6e6e3", "#fcfcfb"
EXPECT = {"T0": 9, "穩": 14, "動搖": 3, "翻": 0, "不可分離": 7, "無法重現": 0}   # design.md §0「期望」
EXPECT_NOTE = {"穩": "≥ 14", "動搖": "≤ 3", "T0": "≈ 9"}
FLOOR = 1e-3   # |Delta|/m below this is drawn on the floor ("≈ 0")

plt.rcParams.update({
    "font.family": ["Heiti TC", "Arial Unicode MS", "sans-serif"], "axes.unicode_minus": False,
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 150,
})


def build() -> list[dict]:
    reg = yaml.safe_load(open(os.path.join(CAMP, "registry.yaml")))["lessons"]
    s2 = {json.load(open(f))["lesson"]: json.load(open(f)) for f in glob.glob(os.path.join(T0, "s2_*.json"))}
    s3 = json.load(open(os.path.join(T0, "s3_summary.json")))["lessons"]
    rows, seen = [], set()
    for e in reg:
        les = e["lesson"]
        if les in seen:
            continue
        seen.add(les)
        r = {"lesson": les, "tier": e["tier"], "priority": e.get("priority"), "m": e.get("m"),
             "m_unit": e.get("m_unit"), "delta": None, "dm": None, "dm_q1": None, "dm_q3": None,
             "same_sign": None, "sigma_over_m": None, "signal_flipped": None, "source": None}
        if les in s3:                                   # T2 (incl. L-TSM04 final)
            d = s3[les]
            r.update(tier="T2", grade=d["grade"], source="t0/s3_summary.json")
            if "delta_median" in d:
                m = d["m"]
                r.update(delta=d["delta_median"], dm=d["delta_median"] / m, dm_q1=d["delta_q1"] / m,
                         dm_q3=d["delta_q3"] / m, same_sign=d["same_sign"],
                         sigma_over_m=d["sigma_seed_old"] / m, signal_flipped=d["signal_flipped"],
                         single_seed_unreadable=d["single_seed_unreadable"])
        elif e["tier"] == "T0":
            r.update(grade="T0", source="registry.yaml")
        else:
            d = s2[les]
            r.update(grade=d["grade"], source=f"t0/s2_{les}.json")
            if d["delta"] is not None and d["delta"].get("full") is not None:
                r.update(delta=d["delta"]["full"], dm=d["delta"]["full"] / d["m"],
                         signal_flipped=bool(d["flipped"]))
        rows.append(r)
    return rows


def fig_delta_m(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.axvspan(FLOOR / 1.6, 0.25, color=GCOLOR["穩"], alpha=0.07, lw=0)
    ax.axvspan(0.25, 1.0, color=GCOLOR["動搖"], alpha=0.12, lw=0)
    ax.axvspan(1.0, 12, color=GCOLOR["翻"], alpha=0.07, lw=0)
    for x, t in ((0.25, "0.25·m"), (1.0, "m")):
        ax.axvline(x, color=MUTED, lw=1.2, ls=(0, (4, 2)))
        ax.text(x, 0.02, t, transform=ax.get_xaxis_transform(), ha="center", color=INK, fontsize=9,
                bbox={"facecolor": SURF, "edgecolor": "none", "pad": 1})
    for xm, t in ((0.04, "|Δ| < 0.25·m"), (0.5, "0.25·m ≤ |Δ| < m"), (3.4, "|Δ| ≥ m")):
        ax.text(xm, 0.94, t, transform=ax.get_xaxis_transform(), ha="center", color=MUTED, fontsize=8.5)
    # hand-placed labels for every point at or near the 0.25*m line (the rest sit deep in the 穩 band)
    LBL = {"L-TSM08": (-40, 16), "L-TSM14": (-40, -16), "L-BP02": (26, 18), "L-TSM06": (26, -16),
           "L-TWX02": (-10, 18), "L-TSM03": (-40, 16), "L-TSM02": (-10, -22), "L-TSM04": (-36, 26),
           "L-TSM01": (34, 24), "L-TWX07": (22, -20)}
    rng = np.random.default_rng(0)
    for yi, tier in ((1, "T1"), (0, "T2")):
        sub = [r for r in rows if r["tier"] == tier and r["dm"] is not None]
        for r in sub:
            x = max(abs(r["dm"]), FLOOR)
            y = yi + rng.uniform(-0.18, 0.18)
            ax.scatter(x, y, s=64, marker="o" if tier == "T1" else "D", color=GCOLOR[r["grade"]],
                       edgecolor=SURF, linewidth=2, zorder=3)
            if r["lesson"] in LBL:
                dx, dy = LBL[r["lesson"]]
                ax.annotate(f"{r['lesson']}（{r['grade']}）", (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha="right" if dx < 0 else "left", va="center", fontsize=8, color=INK,
                            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
        n_floor = sum(abs(r["dm"]) < FLOOR for r in sub)
        if n_floor:
            ax.text(FLOOR, yi - 0.32, f"≈0：{n_floor} 條", ha="center", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(FLOOR / 1.6, 12)
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks([1, 0], ["T1 零參數\nΔ（決定性）", "T2 ML refit\nΔ＝20 種子中位"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("|Δ| / m（對數；m＝讀數到 claim 門檻的裕度，S1 登錄凍結）")
    n1 = sum(r["tier"] == "T1" and r["dm"] is not None for r in rows)
    n2 = sum(r["tier"] == "T2" and r["dm"] is not None for r in rows)
    ax.set_title(f"池修正位移 |Δ|/m 分布（有 Δ 的 {n1} 條 T1 ＋ {n2} 條 T2；無法重現 3 條不給 Δ）",
                 loc="left", color=INK, fontsize=11, pad=10)
    fig.text(0.01, 0.01, "L-TSM06 |Δ|/m＝0.24 落在穩帶，但形狀子條件（mom60 dev_all 五分位 3/4→2/4 負步）翻面，依 D1 記「翻」。"
             "T2 的級別另看同號 ≥ 15/20（見 fig_verdict）。", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(REP, "fig_delta_m.png"))
    plt.close(fig)


def fig_lessons(rows: list[dict]) -> None:
    order = {"T1": 0, "T2": 1, "T0": 2}
    rs = sorted(rows, key=lambda r: (order[r["tier"]], r["priority"] or 9, r["lesson"]))
    CL = 1.6
    fig, ax = plt.subplots(figsize=(9.5, 11))
    ys = np.arange(len(rs))[::-1]
    for y, r in zip(ys, rs):
        g = r["grade"]
        if r["dm"] is None:
            ax.text(0, y, "T0：讀數路徑不經池（不重算）" if g == "T0" else "無法重現（K1 未過，不給 Δ）",
                    ha="center", va="center", fontsize=8, color=MUTED, zorder=5,
                    bbox={"facecolor": SURF, "edgecolor": "none", "pad": 1.5})
        else:
            v = float(np.clip(r["dm"], -CL, CL))
            ax.barh(y, v, height=0.62, color=GCOLOR[g], edgecolor=SURF, linewidth=2, zorder=3)
            if abs(r["dm"]) > CL:
                ax.annotate(f"截斷：實值 {r['dm']:+.2f}", (v, y), xytext=(6 if v < 0 else -6, 0), textcoords="offset points",
                            ha="left" if v < 0 else "right", va="center", fontsize=8, color=SURF, fontweight="bold", zorder=5)
            if r["dm_q1"] is not None:
                lo, hi = (float(np.clip(q, -CL, CL)) for q in (r["dm_q1"], r["dm_q3"]))
                ax.plot([lo, hi], [y, y], color=INK, lw=1.4, zorder=4)
                ax.plot([lo, lo], [y - 0.18, y + 0.18], color=INK, lw=1.4, zorder=4)
                ax.plot([hi, hi], [y - 0.18, y + 0.18], color=INK, lw=1.4, zorder=4)
        tag = g + ("＊" if r.get("single_seed_unreadable") else "") + ("（號誌）" if g == "翻" and r["signal_flipped"] else "")
        ax.text(CL + 0.08, y, tag, va="center", fontsize=8.5, color=INK)
    for x in (-1, -0.25, 0.25, 1):
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (4, 2)), zorder=2)
    ax.axvline(0, color=INK, lw=1, zorder=2)
    ax.set_yticks(ys, [f"{r['lesson']}  [{r['tier']}·{r['priority'] or '–'}]" for r in rs], fontsize=8.5)
    ax.set_xlim(-CL - 0.05, CL + 0.6)
    ax.set_ylim(-0.8, len(rs) - 0.2)
    ax.set_xticks([-1.5, -1, -0.25, 0, 0.25, 1, 1.5], ["−1.5", "−m", "−0.25·m", "0", "+0.25·m", "+m", "+1.5"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ / m（修正池 − 舊池，帶號；T2 為種子中位，黑線＝種子 IQR；超過 ±1.6 截斷並標值）")
    ax.set_title("逐 lesson 池修正位移與 D1 級別（32 條；[層級·優先序]；＊＝原讀數單種子不可讀）",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_lessons.png"))
    plt.close(fig)


def fig_verdict(rows: list[dict]) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    a1.add_patch(plt.Rectangle((15, 0.25), 6, 2, color=GCOLOR["翻"], alpha=0.07, lw=0))
    a1.text(17.8, 1.12, "可分離區\n同號 ≥ 15/20 且\n|Δ中位| ≥ 0.25·m", ha="center", va="top", fontsize=8.5, color=INK)
    a1.axvline(15, color=MUTED, lw=1.2, ls=(0, (4, 2)))
    a1.axhline(0.25, color=MUTED, lw=1.2, ls=(0, (4, 2)))
    a1.axhline(1.0, color=GRID, lw=1.2)
    a1.text(0.6, 1.0, "m", va="bottom", fontsize=8.5, color=MUTED)
    a1.text(0.6, 0.25, "0.25·m", va="bottom", fontsize=8.5, color=MUTED)
    offs = {"L-TSM01": (-8, 8), "L-TSM04": (-8, -14), "L-TSM02": (6, 6), "L-TSM03": (6, -4),
            "L-TWX06": (6, -4), "L-TWX07": (-8, 8)}
    for r in rows:
        if r["tier"] != "T2" or r["dm"] is None:
            continue
        filled = not r["single_seed_unreadable"]
        a1.scatter(r["same_sign"], abs(r["dm"]), s=80, marker="D",
                   facecolor=GCOLOR["不可分離"] if filled else SURF, edgecolor=GCOLOR["不可分離"], linewidth=2, zorder=3)
        dx, dy = offs.get(r["lesson"], (6, 6))
        a1.annotate(f"{r['lesson']} σ/m={r['sigma_over_m']:.2f}", (r["same_sign"], abs(r["dm"])),
                    xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left",
                    fontsize=8, color=INK)
    a1.scatter([], [], s=60, marker="D", facecolor=GCOLOR["不可分離"], edgecolor=GCOLOR["不可分離"], label="不可分離")
    a1.scatter([], [], s=60, marker="D", facecolor=SURF, edgecolor=GCOLOR["不可分離"], linewidth=2,
               label="不可分離＋原讀數單種子不可讀（σ_seed ≥ m）")
    a1.legend(loc="upper left", fontsize=8, frameon=False)
    a1.set_xlim(0, 21)
    a1.set_ylim(0, 1.25)
    a1.set_xlabel("同號種子數（/20）")
    a1.set_ylabel("|Δ 中位| / m")
    a1.set_title("T2：6 條可測全落在可分離區外（L-TWX05 無法重現）", loc="left", fontsize=10.5, color=INK)

    act = Counter(r["grade"] for r in rows)
    y = np.arange(len(GRADES))[::-1]
    a2.barh(y + 0.2, [EXPECT[g] for g in GRADES], height=0.36, color=SURF, edgecolor=MUTED, linewidth=1.4,
            label="卡片期望（§0「期望」）")
    a2.barh(y - 0.2, [act[g] for g in GRADES], height=0.36, color=[GCOLOR[g] for g in GRADES],
            edgecolor=SURF, linewidth=2, label="實測")
    for yi, g in zip(y, GRADES):
        a2.text(EXPECT[g] + 0.3, yi + 0.2, EXPECT_NOTE.get(g, str(EXPECT[g])), va="center", fontsize=8.5, color=MUTED)
        a2.text(act[g] + 0.3, yi - 0.2, str(act[g]), va="center", fontsize=9, color=INK, fontweight="bold")
    a2.set_yticks(y, list(GRADES))
    a2.set_xlim(0, 17)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("lesson 條數（共 32）")
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=SURF, edgecolor=MUTED, linewidth=1.4),
                       plt.Rectangle((0, 0), 1, 1, facecolor=INK)],
              labels=["卡片期望（§0「期望」）", "實測（色＝級別）"], loc="lower right", fontsize=8, frameon=False)
    a2.set_title("分流結果 vs 期望：翻 2（P3 未命中 → D2）", loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_verdict.png"))
    plt.close(fig)


def main() -> None:
    rows = build()
    cnt = Counter(r["grade"] for r in rows)
    assert len(rows) == 32, len(rows)
    # S3 hand-off (HH-834 [進度] 15:20): T0 6 / 穩 14 / 動搖 1 / 翻 2 / 不可分離 6 / 無法重現 3
    assert dict(cnt) == {"T0": 6, "穩": 14, "動搖": 1, "翻": 2, "不可分離": 6, "無法重現": 3}, cnt
    out = {"campaign_id": "TWD-DAT-005", "stage": "S4", "counts": {g: cnt[g] for g in GRADES},
           "lessons": rows, "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(os.path.join(T0, "s4_summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    fig_delta_m(rows)
    fig_lessons(rows)
    fig_verdict(rows)
    for r in rows:
        dm = "—" if r["dm"] is None else f"{r['dm']:+.3f}"
        print(f"{r['lesson']:8s} {r['tier']}  p{r['priority'] or '-'}  {r['grade']:5s} Δ/m {dm}")
    print({g: cnt[g] for g in GRADES})


if __name__ == "__main__":
    main()
