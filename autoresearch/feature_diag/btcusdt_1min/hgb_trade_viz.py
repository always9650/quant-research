"""Visualize HGB two-stage predictions as paired entry/exit trades on BTCUSDT.

Replicates gbdt_wf_probe.py frozen spec: fold 0, h=30, c=10bps, arm A (94 feats).
Sequential (non-overlapping) execution: enter when P(move)>0.5, direction from
P(up|move), exit mechanically at t+h, cost 10bps round-trip.
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = "~/Documents/RLHF_Quant"
NPY = os.path.join(ROOT, "Datas", "BTCUSDT_1min_v3.npy")
TXT = os.path.join(ROOT, "Datas", "BTCUSDT_1min_v3.txt")
OUT = os.path.dirname(os.path.abspath(__file__))

HEAD_DROP, TRAIN_LEN, PURGE, TEST_LEN = 5000, 460_000, 1440, 115_000
H = int(sys.argv[1]) if len(sys.argv) > 1 else 30
C_BPS, COST = 10, 10.0
# zoom window sizes scale with holding period
DAY = 1440 if H >= 30 else 360     # main zoom: 24h (h=30) / 6h (h=1)
SUB = 240 if H >= 30 else 60       # ultra zoom: 4h / 1h
DAY_LBL = "24 小時" if H >= 30 else "6 小時"
SUB_LBL = "4 小時" if H >= 30 else "1 小時"
HGB_KW = dict(max_depth=4, max_iter=400, learning_rate=0.03,
              l2_regularization=5.0, min_samples_leaf=40,
              early_stopping=False, random_state=42)

# colors (validated): win green, loss red, prob blue; ink/gray for price
WIN, LOSS, PROB = "#008300", "#e34948", "#2a78d6"
INK, GRAY, SURF = "#0b0b0b", "#52514e", "#fcfcfb"

plt.rcParams.update({
    "font.sans-serif": ["PingFang TC", "Arial Unicode MS", "Heiti TC", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": "#d5d4d0", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6,
    "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK,
    "axes.labelcolor": GRAY, "font.size": 10,
})

t0 = time.time()
cols = [c.strip() for c in open(TXT).read().splitlines() if c.strip()]
feat_names = cols[5:]
assert len(feat_names) == 94
arr = np.load(NPY, mmap_mode="r")

s = HEAD_DROP
tr = np.arange(s, s + TRAIN_LEN)
te = np.arange(s + TRAIN_LEN + PURGE, s + TRAIN_LEN + PURGE + TEST_LEN)

date_te = np.asarray(arr[te, 0], dtype=np.float64)
close_tr = np.asarray(arr[tr, 4], dtype=np.float64)
close_te = np.asarray(arr[te, 4], dtype=np.float64)
Xtr = np.asarray(arr[np.ix_(tr, np.arange(5, 99))], dtype=np.float32)
Xte = np.asarray(arr[np.ix_(te, np.arange(5, 99))], dtype=np.float32)
print(f"[{time.time()-t0:.0f}s] loaded train {Xtr.shape} test {Xte.shape}")

# labels: forward log return over h bars, *within* each contiguous block
def fwd_ret(close, h):
    r = np.full(len(close), np.nan)
    r[:-h] = np.log(close[h:] / close[:-h])
    return r

r_tr, r_te = fwd_ret(close_tr, H), fwd_ret(close_te, H)
v_tr = np.isfinite(r_tr)
thr = C_BPS * 1e-4
ya_tr = (np.abs(r_tr[v_tr]) > thr).astype(np.int64)

ca = HistGradientBoostingClassifier(**HGB_KW)
ca.fit(Xtr[v_tr], ya_tr)
print(f"[{time.time()-t0:.0f}s] activity model fit (move_frac train={ya_tr.mean():.3f})")

m_tr = ya_tr == 1
yd_tr = (r_tr[v_tr][m_tr] > 0).astype(np.int64)
cd = HistGradientBoostingClassifier(**HGB_KW)
cd.fit(Xtr[v_tr][m_tr], yd_tr)
print(f"[{time.time()-t0:.0f}s] direction model fit (n_move={m_tr.sum()}, up_frac={yd_tr.mean():.3f})")

pa = ca.predict_proba(Xte)[:, 1]
pu = cd.predict_proba(Xte)[:, 1]
print(f"[{time.time()-t0:.0f}s] predicted; P(move)>0.5 on {int((pa>0.5).sum())}/{len(pa)} test bars")

# ---- sequential non-overlapping trades -------------------------------------
trades = []  # (i_entry, i_exit, sgn, gross_bps, net_bps)
i, n = 0, len(te)
while i < n - H:
    if pa[i] > 0.5 and np.isfinite(r_te[i]):
        sgn = 1.0 if pu[i] > 0.5 else -1.0
        gross = sgn * r_te[i] * 1e4
        trades.append((i, i + H, sgn, gross, gross - COST))
        i += H
    else:
        i += 1
trades = np.array(trades, dtype=object)
gross_a = np.array([t[3] for t in trades]); net_a = np.array([t[4] for t in trades])
print(f"sequential trades={len(trades)} winrate(gross>0)={np.mean(gross_a>0):.3f} "
      f"mean_gross={gross_a.mean():+.2f}bps mean_net={net_a.mean():+.2f}bps")

dts = np.array([datetime.fromtimestamp(x, tz=timezone.utc) for x in date_te])

# ---- pick zoom windows: densest main window, densest sub inside it ---------
entries = np.array([t[0] for t in trades])
cnt = np.zeros(n - DAY)
for e in entries:
    lo = max(0, e - DAY + 1)
    cnt[lo:min(e + 1, n - DAY)] += 1
z0 = int(np.argmax(cnt)); z1 = z0 + DAY
in_day = [t for t in trades if z0 <= t[0] < z1]

cnt4 = np.zeros(DAY - SUB)
for t in in_day:
    e = t[0] - z0
    lo = max(0, e - SUB + 1)
    cnt4[lo:min(e + 1, DAY - SUB)] += 1
q0 = z0 + int(np.argmax(cnt4)); q1 = q0 + SUB
in_sub = [t for t in trades if q0 <= t[0] < q1]
print(f"zoom day {dts[z0]} .. {dts[z1-1]}  trades={len(in_day)}")
print(f"zoom 4h  {dts[q0]} .. {dts[q1-1]}  trades={len(in_sub)}")


def draw_trades(ax, tlist, lw=1.4, ms=9, annotate=False, shade=True):
    for (ie, ix, sgn, gross, net) in tlist:
        col = WIN if net > 0 else LOSS
        if shade:  # 持倉期間底色帶：進場到出場的整段都在場內
            ax.axvspan(dts[ie], dts[ix], color=col, alpha=0.08, lw=0, zorder=1)
        ax.plot([dts[ie], dts[ix]], [close_te[ie], close_te[ix]],
                color=col, lw=lw, alpha=0.9, zorder=4)
        ax.plot(dts[ie], close_te[ie], marker="^" if sgn > 0 else "v",
                color=col, ms=ms, mec="white", mew=0.8, zorder=5)
        # 出場 = 空心圓、最高 zorder：即使下一筆同刻再進場也不會被三角形蓋住
        ax.plot(dts[ix], close_te[ix], marker="o", mfc="white", mec=col,
                ms=ms * 0.7, mew=1.6, zorder=6)
        if annotate:
            ax.annotate(f"{net:+.0f}", (dts[ix], close_te[ix]),
                        textcoords="offset points", xytext=(2, 6 if sgn > 0 else -12),
                        fontsize=8, color=col)


# position state per test bar: +1 long / 0 flat / -1 short
pos = np.zeros(n)
for (ie, ix, sgn, gross, net) in trades:
    pos[ie:ix] = sgn


fig = plt.figure(figsize=(14, 14))
gs = fig.add_gridspec(5, 1, height_ratios=[1.1, 1.6, 0.7, 1.6, 0.55], hspace=0.5)

# (1) full test window overview
ax0 = fig.add_subplot(gs[0])
step = 40
ax0.plot(dts[::step], close_te[::step], color=GRAY, lw=0.9)
ax0.axvspan(dts[z0], dts[z1 - 1], color=PROB, alpha=0.15, lw=0)
ax0.set_title("BTCUSDT 1MIN — walk-forward fold 0 測試窗全景（2018，115k bars）；"
              "zoomband", loc="left", fontsize=11, color=INK)
ax0.set_ylabel("Close (USDT)")
ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

# (2) 24h zoom
ax1 = fig.add_subplot(gs[1])
ax1.plot(dts[z0:z1], close_te[z0:z1], color=GRAY, lw=1.0)
draw_trades(ax1, in_day)
w = sum(1 for t in in_day if t[4] > 0)
g = np.mean([t[3] for t in in_day]) if in_day else 0
nn = np.mean([t[4] for t in in_day]) if in_day else 0
ax1.set_title(f"{DAY_LBL}放大 — HGB 配對交易 {len(in_day)} 筆"
              f"（▲做多進場 ▼放空進場 ○空心圓=出場（進場+{H}min）；底色帶=持倉期間；綠=淨賺 紅=淨虧）"
              f"｜毛利均 {g:+.1f}bps、淨均 {nn:+.1f}bps、淨勝 {w}/{len(in_day)}",
              loc="left", fontsize=11, color=INK)
ax1.set_ylabel("Close (USDT)")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# (3) P(move) under the 24h zoom
ax2 = fig.add_subplot(gs[2], sharex=ax1)
ax2.plot(dts[z0:z1], pa[z0:z1], color=PROB, lw=0.9)
ax2.axhline(0.5, color=INK, lw=0.8, ls="--")
ax2.set_ylim(0, 1)
ax2.set_ylabel("P(move)")
ax2.set_title("activity 模型輸出 P(move)：虛線 0.5 = 進場門檻", loc="left",
              fontsize=10, color=GRAY)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# (4) 4h ultra zoom with per-trade net annotation
ax3 = fig.add_subplot(gs[3])
ax3.plot(dts[q0:q1], close_te[q0:q1], color=GRAY, lw=1.2)
draw_trades(ax3, in_sub, lw=1.8, ms=11, annotate=True)
ax3.set_title(f"{SUB_LBL}超放大（{dts[q0]:%Y-%m-%d %H:%M} 起）— 每筆標注淨損益 bps"
              f"（毛利 − 10bps 成本）", loc="left", fontsize=11, color=INK)
ax3.set_ylabel("Close (USDT)")
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# (5) position state under the ultra zoom: entry -> hold ... -> exit as steps
ax4 = fig.add_subplot(gs[4], sharex=ax3)
ax4.step(dts[q0:q1], pos[q0:q1], where="post", color=INK, lw=1.2)
ax4.fill_between(dts[q0:q1], 0, pos[q0:q1], step="post",
                 where=pos[q0:q1] > 0, color=WIN, alpha=0.25, lw=0)
ax4.fill_between(dts[q0:q1], 0, pos[q0:q1], step="post",
                 where=pos[q0:q1] < 0, color=LOSS, alpha=0.25, lw=0)
ax4.set_ylim(-1.4, 1.4)
ax4.set_yticks([-1, 0, 1], ["-1 空", "0 空手", "+1 多"])
ax4.set_title("部位狀態（與上圖同時間軸）— 水平段=持倉中，跳變=進出場", loc="left",
              fontsize=10, color=GRAY)
ax4.set_xlabel("UTC time")
ax4.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

fig.suptitle(f"HGB 兩階段模型（h={H}、c=10bps、fold 0 / 2018）— 進出場配對可視化",
             fontsize=13, fontweight="bold", x=0.07, ha="left", color=INK)
p1 = os.path.join(OUT, f"hgb_trades_fold0_h{H}.png")
fig.savefig(p1, dpi=130, bbox_inches="tight")
print("saved", p1)

# equity curve of sequential policy vs buy&hold, full test window
fig2, ax = plt.subplots(figsize=(14, 4.5))
eq = np.zeros(n)
for (ie, ix, sgn, gross, net) in trades:
    eq[ix:] += net
bh = (close_te / close_te[0] - 1) * 1e4
ax.plot(dts[::step], eq[::step], color=LOSS, lw=1.4, label="HGB 序列策略 累計淨損益")
ax.plot(dts[::step], np.cumsum(np.where(np.arange(n) % step == 0, 0, 0))[::step] + bh[::step],
        color=GRAY, lw=1.0, label="Buy & Hold（同刻度 bps）")
ax.axhline(0, color=INK, lw=0.8)
ax.legend(loc="lower left", frameon=False)
ax.set_title(f"整個測試窗的累計淨損益（bps）— {len(trades)} 筆序列交易，"
             f"毛利均 {gross_a.mean():+.2f}bps、淨均 {net_a.mean():+.2f}bps/筆",
             loc="left", fontsize=11, color=INK)
ax.set_ylabel("cumulative bps")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
p2 = os.path.join(OUT, f"hgb_equity_fold0_h{H}.png")
fig2.savefig(p2, dpi=130, bbox_inches="tight")
print("saved", p2)
print(f"[{time.time()-t0:.0f}s] done")
