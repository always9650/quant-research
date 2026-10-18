"""TWD-DAT-006 S2 -- the three standard figures, from S1 T0 only (no recompute, no rerun).

K2 fired (P_old 0.385 < 0.5), so only the old arm has a bootstrap; the full arm is drawn as its
K1 point estimate only. This card has no NAV and no folds, so two standard figures are swapped
(T2 report §3 states why):

    fig_quintiles.png  quintile point estimates (old, full) + old-arm block-bootstrap 90% band  (for: NAV vs null band)
    fig_steps.png      four adjacent steps, bootstrap median + 90% CI, three faces             (for: per-fold bar)
    fig_verdict.png    neg-step distribution | P per face / block length vs [0.3, 0.8] and K2 0.5 |
                       Q3->Q4 step bootstrap histogram with old / full point estimates          (verdict diagnostic)

Inputs: t0/s1_old.json, t0/s1_full.json, t0/s1_summary.json, t0/s1_boot_L20_dev_all.npz
(the npz is gitignored; `tools/s1_shape_boot.py` regenerates it deterministically, seed 946).
The script asserts that the npz reproduces the JSON readings before drawing.

    uv run python autoresearch/tw_shape_resolvability/tools/s2_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.join(HERE, "..")
T0 = os.path.join(CAMP, "t0")
REP = os.path.join(CAMP, "reports")

OLD, FULL = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURF, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e3", "#fcfcfb", "#d9d9d4"
STEPS = ("Q1->Q2", "Q2->Q3", "Q3->Q4", "Q4->Q5")
FACES = (("L20", "dev_all（判準面）"), ("dev_wvalid_L20", "dev_wvalid（只報）"), ("inner_val_L20", "inner_val（只報）"))

plt.rcParams.update({
    "font.family": ["Heiti TC", "Arial Unicode MS", "sans-serif"], "axes.unicode_minus": False,
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 150,
})


def load():
    old = json.load(open(os.path.join(T0, "s1_old.json")))
    full = json.load(open(os.path.join(T0, "s1_full.json")))
    summ = json.load(open(os.path.join(T0, "s1_summary.json")))
    z = np.load(os.path.join(T0, "s1_boot_L20_dev_all.npz"))
    Q = z["old_Q"]
    assert "full_Q" not in z.files and full["boot"] is None and full["stopped"] == "K2"
    # the npz must reproduce the T0 readings it is drawn next to
    b = old["boot"]["L20"]
    neg = (np.diff(Q, axis=1) < 0).sum(axis=1)
    assert len(Q) == b["n_valid"] == 1000
    assert abs((neg >= 3).mean() - b["P_neg_ge3"]) < 1e-12
    s34 = np.diff(Q, axis=1)[:, 2]
    assert np.allclose(np.percentile(s34, [5, 95]), b["step34_ci90_bps"])
    assert np.allclose(np.percentile(Q, [5, 95], axis=0).T, b["q_ci90_bps"])
    assert {str(k): int(v) for k, v in zip(*np.unique(neg, return_counts=True))} == \
        {k: v for k, v in b["neg_steps_dist"].items() if v}
    assert summ["P_old"] == b["P_neg_ge3"]
    return old, full, summ, Q, neg, s34


def fig_quintiles(old, full, Q):
    qo = np.array(old["point"]["dev_all"]["q_bps"])
    qf = np.array(full["point"]["dev_all"]["q_bps"])
    lo, hi = np.percentile(Q, [5, 95], axis=0)
    x = np.arange(1, 6)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.fill_between(x, lo, hi, color=OLD, alpha=0.14, lw=0, label="old 臂 bootstrap 90% 帶（20 日區塊 × 1000）")
    ax.plot(x, qo, color=OLD, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=f"old 點估計（負步 {old['k1']['neg_steps']}/4）")
    ax.plot(x, qf, color=FULL, lw=2, marker="s", ms=8, mec=SURF, mew=2, label=f"full 點估計（負步 {full['k1']['neg_steps']}/4；未跑 bootstrap，K2）")
    for i in (2, 3):   # the higher of the two points is labelled above, the lower below
        for q, nm in ((qo, "old"), (qf, "full")):
            up = q[i] >= max(qo[i], qf[i])
            ax.annotate(f"{nm} {q[i]:+.0f}", (x[i], q[i]), xytext=(0, 10 if up else -18),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [f"Q{i}" for i in x])
    ax.set_xlabel("breadth 五分位（Q1 = 市場最弱；分母＝池）")
    ax.set_ylabel("進場日 cohort 淨報酬均值（bps，持有 20 日）")
    ax.set_title("mom60 × breadth 五分位（dev_all，aprime 池）：點估計 vs 抽樣帶", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_quintiles.png"))
    plt.close(fig)


def fig_steps(old, full):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True)
    x = np.arange(len(STEPS))
    for ax, (key, title) in zip(axes, FACES):
        b = old["boot"][key]
        med = np.array([b["steps_median_bps"][s] for s in STEPS])
        ci = np.array([b["steps_ci90_bps"][s] for s in STEPS])
        face = "dev_all" if key == "L20" else key.removesuffix("_L20")
        pt_o = np.diff(old["point"][face]["q_bps"])
        pt_f = np.diff(full["point"][face]["q_bps"])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.vlines(x, ci[:, 0], ci[:, 1], color=OLD, lw=2, alpha=0.55)
        ax.plot(x, med, ls="none", marker="o", ms=8, color=OLD, mec=SURF, mew=2, label="old bootstrap 中位＋90% CI")
        ax.plot(x - 0.18, pt_o, ls="none", marker="_", ms=12, mew=2, color=OLD, label="old 點估計")
        ax.plot(x + 0.18, pt_f, ls="none", marker="_", ms=12, mew=2, color=FULL, label="full 點估計（無 CI，K2）")
        ax.set_xticks(x, ["Q1→Q2", "Q2→Q3", "Q3→Q4", "Q4→Q5"], fontsize=8.5)
        ax.set_title(f"{title}\nn = {old['point'][face]['n']}，P(負步 ≥ 3) = {b['P_neg_ge3']:.3f}",
                     loc="left", fontsize=9.5, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("相鄰五分位差（bps）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("四個相鄰步：只有 dev_all 的 Q3→Q4 被當成「形狀」，但每一步的 90% CI 都很寬",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_steps.png"))
    plt.close(fig)


def fig_verdict(old, full, neg, s34):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.0, 4.0), gridspec_kw={"width_ratios": [1, 1.1, 1.3]})
    # (a) negative-step count distribution
    cnt = np.bincount(neg, minlength=5)
    a1.bar(np.arange(5), cnt, width=0.8, color=[BAND] * 3 + [OLD] * 2, edgecolor=SURF, linewidth=2)
    for k, c in enumerate(cnt):
        a1.text(k, c + 8, str(c), ha="center", color=INK, fontsize=9)
    a1.set_xticks(range(5))
    a1.set_xlabel("負步數（/4）")
    a1.set_ylabel("重抽次數（B = 1000）")
    a1.set_title(f"(a) dev_all L20：負步 ≥ 3 占 {(neg >= 3).mean():.3f}\n點估計 old = 3、full = 2",
                 loc="left", fontsize=9.5, color=INK)
    a1.grid(axis="x", visible=False)
    # (b) P per face / block length vs the frozen band and K2
    rows = [("dev_all L20（判準）", "L20"), ("dev_all L10", "L10"), ("dev_all L40", "L40"),
            ("dev_wvalid L20", "dev_wvalid_L20"), ("inner_val L20", "inner_val_L20")]
    y = np.arange(len(rows))[::-1]
    a2.axvspan(0.3, 0.8, color=BAND, alpha=0.5, lw=0)
    a2.axvline(0.5, color=INK, lw=1, ls="--")
    a2.text(0.5, len(rows) - 0.35, " K2 = 0.5", color=INK, fontsize=8.5, va="bottom")
    a2.text(0.55, -0.85, "卡片「成立」帶 [0.3, 0.8]", color=MUTED, fontsize=8.5, ha="center")
    for yi, (lab, key) in zip(y, rows):
        p = old["boot"][key]["P_neg_ge3"]
        main = key == "L20"
        a2.plot(p, yi, marker="o", ms=9 if main else 7, color=OLD, mec=SURF, mew=2, alpha=1 if main else 0.6)
        a2.text(p + 0.03, yi, f"{p:.3f}", va="center", color=INK, fontsize=9)
    a2.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    a2.set_xlim(0, 1)
    a2.set_ylim(-1.2, len(rows) - 0.1)
    a2.set_xlabel("old 臂 P(負步 ≥ 3)")
    a2.set_title("(b) 只有 dev_all L20 進判準；其餘只報", loc="left", fontsize=9.5, color=INK)
    a2.grid(axis="y", visible=False)
    # (c) Q3->Q4 step bootstrap distribution
    po = old["k1"]["q_bps"][3] - old["k1"]["q_bps"][2]
    pf = full["k1"]["q_bps"][3] - full["k1"]["q_bps"][2]
    lo, hi = np.percentile(s34, [5, 95])
    a3.hist(s34, bins=40, color=OLD, alpha=0.55, edgecolor=SURF, linewidth=1)
    a3.axvline(0, color=MUTED, lw=0.8)
    for v in (lo, hi):
        a3.axvline(v, color=OLD, lw=1.2, ls=":")
    a3.axvline(po, color=OLD, lw=2)
    a3.axvline(pf, color=FULL, lw=2)
    ytop = a3.get_ylim()[1]
    a3.text(po - 8, ytop * 0.93, f"old {po:+.1f}", color=INK, ha="right", fontsize=9)
    a3.text(pf + 8, ytop * 0.93, f"full {pf:+.1f}", color=INK, ha="left", fontsize=9)
    a3.text(lo, ytop * 0.78, f"5%\n{lo:+.0f}", color=MUTED, ha="right", fontsize=8.5)
    a3.text(hi, ytop * 0.78, f"95%\n{hi:+.0f}", color=MUTED, ha="left", fontsize=8.5)
    a3.set_xlabel("Q3→Q4 步（bps）")
    a3.set_ylabel("重抽次數")
    a3.set_title("(c) old 臂 Q3→Q4：兩臂點估計都在 90% CI 中央\n卡片期望 ±50，實測約 ±270", loc="left",
                 fontsize=9.5, color=INK)
    a3.grid(axis="x", visible=False)
    fig.suptitle("裁決診斷：K2 觸發（P_old = 0.385 < 0.5）→ 停在 old 臂；原形狀子句一開始就解析不了",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "fig_verdict.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs(REP, exist_ok=True)
    old, full, summ, Q, neg, s34 = load()
    fig_quintiles(old, full, Q)
    fig_steps(old, full)
    fig_verdict(old, full, neg, s34)
    for f in ("fig_quintiles.png", "fig_steps.png", "fig_verdict.png"):
        print("wrote", os.path.join(REP, f))


if __name__ == "__main__":
    main()
