"""rulelib_htf1 — shared matplotlib style for the report figures (campaign palette, validated for CVD separation:
#2a78d6 / #eb6834 / #1baf7a / #eda100 / #e87ba4 on the #fcfcfb surface). Every figure keeps a legend plus direct
labels, so series identity never rests on colour alone.

P6-P8 figures were written before this module and keep their own inline style; they are left untouched so their
committed png files stay reproducible bit-for-bit."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

plt.rcParams.update({"font.sans-serif": ["Heiti TC", "Arial Unicode MS", "DejaVu Sans"], "axes.unicode_minus": False})

SURF = "#fcfcfb"; INK = "#1c1c1a"; INK2 = "#5c5c58"; GRID = "#e4e4df"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
PLATEAU = (60, 800)          # the 60-800h Sharpe plateau found in P3


def style(a, grid=True):
    a.set_facecolor(SURF)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)
    a.tick_params(colors=INK2, labelsize=9, length=3)
    if grid:
        a.grid(True, color=GRID, lw=0.7, zorder=0)
    a.set_axisbelow(True)
    return a


def fig(ncols=2, w=13.0, h=5.3, ratios=None, wspace=0.26):
    kw = dict(wspace=wspace) if ratios is None else dict(width_ratios=ratios, wspace=wspace)
    f, ax = plt.subplots(1, ncols, figsize=(w, h), facecolor=SURF, gridspec_kw=kw)
    ax = [ax] if ncols == 1 else list(ax)
    for a in ax:
        style(a)
    return f, ax


def title(a, t, pad=10):
    a.set_title(t, fontsize=11.5, color=INK, loc="left", pad=pad)


def plateau_band(a, label=True, y=None):
    a.axvspan(*PLATEAU, color="#2a78d6", alpha=0.055, zorder=0)
    if label:
        a.text(PLATEAU[0] * 1.08, y, "60–800h 高原（P3）", fontsize=8.5, color=INK2, va="top")


def endlabel(a, x, y, text, color, dx=7, dy=0):
    a.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=color, va="center")


def save(f, path):
    f.savefig(path, dpi=170, facecolor=SURF, bbox_inches="tight")
    print(f"png written: {path.name}")
