"""Interactive TradingView-style viewer for HGB two-stage trades on BTCUSDT.

Interactive successor of autoresearch/feature_diag/btcusdt_1min/hgb_trade_viz.py
(same frozen spec: two-stage activity/direction HGB, c=10bps, sequential
non-overlapping execution, fixed t+h exit, 10bps round-trip cost).

Design (vs the static PNG script):
  1. Lazy windows — the browser never receives the full test window; the
     backend serves one 24h slice (1440 bars) per request plus a decimated
     overview (~1/40 bars). Model predictions are cached to an .npz next to
     the original viz outputs, so subsequent launches skip both the HGB fits
     and the 94-feature matrix load entirely (mmap of Date/OHLC only).
  2. Random-jump button — jump to a uniformly random 24h window anywhere in
     the test range (also: prev/next day, back-to-densest, click-to-jump on
     the overview).
  3. 1h ultra zoom — sliced client-side from the already-loaded 24h buffer
     (no extra request), manually switchable via prev/next hour, an hour
     dropdown, or clicking the 24h chart.

Usage:
    uv run python tools/feature_diagnostics/hgb_trade_viewer.py \
        [--h 30] [--fold 0] [--port 8752] [--rebuild]
    # then open http://127.0.0.1:8752
Requires internet on first page load (lightweight-charts via unpkg CDN).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPY = os.path.join(ROOT, "Datas", "BTCUSDT_1min_v3.npy")
TXT = os.path.join(ROOT, "Datas", "BTCUSDT_1min_v3.txt")
CACHE_DIR = os.path.join(ROOT, "autoresearch", "feature_diag", "btcusdt_1min")

HEAD_DROP, TRAIN_LEN, PURGE, TEST_LEN, STRIDE = 5000, 460_000, 1440, 115_000, 570_262
C_BPS, COST = 10, 10.0
DAY, SUB = 1440, 60                    # 24h main window / 1h ultra zoom
OVERVIEW_STEP = 40
HGB_KW = dict(max_depth=4, max_iter=400, learning_rate=0.03,
              l2_regularization=5.0, min_samples_leaf=40,
              early_stopping=False, random_state=42)


# ---------------------------------------------------------------- data layer
def fwd_ret(close: np.ndarray, h: int) -> np.ndarray:
    r = np.full(len(close), np.nan)
    r[:-h] = np.log(close[h:] / close[:-h])
    return r


def build_cache(fold: int, h: int, path: str):
    """Fit the two-stage HGB (train window) and cache test-window predictions.
    Feature matrices are only materialized here; the server never needs them."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    arr = np.load(NPY, mmap_mode="r")
    s = HEAD_DROP + fold * STRIDE
    tr = np.arange(s, s + TRAIN_LEN)
    te = np.arange(s + TRAIN_LEN + PURGE, s + TRAIN_LEN + PURGE + TEST_LEN)
    close_tr = np.asarray(arr[tr, 4], dtype=np.float64)
    Xtr = np.asarray(arr[np.ix_(tr, np.arange(5, 99))], dtype=np.float32)
    Xte = np.asarray(arr[np.ix_(te, np.arange(5, 99))], dtype=np.float32)
    print(f"[{time.time()-t0:.0f}s] loaded train {Xtr.shape} test {Xte.shape}",
          flush=True)

    r_tr = fwd_ret(close_tr, h)
    v_tr = np.isfinite(r_tr)
    thr = C_BPS * 1e-4
    ya = (np.abs(r_tr[v_tr]) > thr).astype(np.int64)
    ca = HistGradientBoostingClassifier(**HGB_KW)
    ca.fit(Xtr[v_tr], ya)
    print(f"[{time.time()-t0:.0f}s] activity model fit "
          f"(move_frac={ya.mean():.3f})", flush=True)
    m = ya == 1
    yd = (r_tr[v_tr][m] > 0).astype(np.int64)
    cd = HistGradientBoostingClassifier(**HGB_KW)
    cd.fit(Xtr[v_tr][m], yd)
    print(f"[{time.time()-t0:.0f}s] direction model fit "
          f"(n_move={int(m.sum())})", flush=True)

    pa = ca.predict_proba(Xte)[:, 1]
    pu = cd.predict_proba(Xte)[:, 1]
    del Xtr, Xte
    np.savez_compressed(path, pa=pa.astype(np.float32),
                        pu=pu.astype(np.float32))
    print(f"[{time.time()-t0:.0f}s] cache saved -> {path}", flush=True)


class Store:
    """Test-window state served in lazy slices."""

    def __init__(self, fold: int, h: int, rebuild: bool):
        self.fold, self.h = fold, h
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = os.path.join(CACHE_DIR, f"hgb_viewer_cache_f{fold}_h{h}.npz")
        if rebuild or not os.path.exists(cache):
            print("[cache] miss — fitting HGB (one-off, a couple of minutes)",
                  flush=True)
            build_cache(fold, h, cache)
        z = np.load(cache)
        self.pa, self.pu = z["pa"].astype(np.float64), z["pu"].astype(np.float64)

        arr = np.load(NPY, mmap_mode="r")          # OHLC only — no features
        s = HEAD_DROP + fold * STRIDE
        te = np.arange(s + TRAIN_LEN + PURGE, s + TRAIN_LEN + PURGE + TEST_LEN)
        raw = np.asarray(arr[np.ix_(te, np.arange(0, 5))], dtype=np.float64)
        self.ts = raw[:, 0].astype(np.int64)
        self.ohlc = raw[:, 1:5]
        self.n = len(te)
        self.r = fwd_ret(self.ohlc[:, 3], h)
        self._build_trades()

    def _build_trades(self):
        """Sequential non-overlapping execution, verbatim from hgb_trade_viz."""
        h, n = self.h, self.n
        close = self.ohlc[:, 3]
        trades, i = [], 0
        while i < n - h:
            if self.pa[i] > 0.5 and np.isfinite(self.r[i]):
                sgn = 1.0 if self.pu[i] > 0.5 else -1.0
                gross = sgn * self.r[i] * 1e4
                trades.append(dict(
                    ei=i, xi=i + h, et=int(self.ts[i]), xt=int(self.ts[i + h]),
                    ep=round(float(close[i]), 2), xp=round(float(close[i + h]), 2),
                    sgn=int(sgn), gross=round(float(gross), 2),
                    net=round(float(gross - COST), 2)))
                i += h
            else:
                i += 1
        self.trades = trades
        self.entries = np.array([t["ei"] for t in trades], dtype=np.int64)
        self.exits = np.array([t["xi"] for t in trades], dtype=np.int64)
        nets = np.array([t["net"] for t in trades])
        gross = np.array([t["gross"] for t in trades])
        self.stats = dict(
            n_trades=len(trades),
            winrate=round(float(np.mean(gross > 0)), 3) if len(trades) else 0,
            mean_gross=round(float(gross.mean()), 2) if len(trades) else 0,
            mean_net=round(float(nets.mean()), 2) if len(trades) else 0)
        # densest 24h window (default view) — same criterion as the PNG script
        cnt = np.zeros(self.n - DAY)
        for e in self.entries:
            lo = max(0, e - DAY + 1)
            cnt[lo:min(e + 1, self.n - DAY)] += 1
        self.densest_i0 = int(np.argmax(cnt))
        # position state per bar (+1/0/-1) for the sub-pane histogram
        self.pos = np.zeros(self.n, dtype=np.int8)
        for t in trades:
            self.pos[t["ei"]:t["xi"]] = t["sgn"]
        # equity curve (cumulative net bps, booked at exit)
        delta = np.zeros(self.n)
        for t in trades:
            if t["xi"] < self.n:
                delta[t["xi"]] += t["net"]
        self.eq = np.cumsum(delta)

    # ------------------------------------------------------------ API bodies
    def meta(self):
        idx = np.arange(0, self.n, OVERVIEW_STEP)
        return dict(
            symbol="BTCUSDT 1MIN", fold=self.fold, h=self.h, c_bps=C_BPS,
            cost_bps=COST, n=self.n, day=DAY, sub=SUB,
            t0=int(self.ts[0]), t1=int(self.ts[-1]),
            densest_i0=self.densest_i0, stats=self.stats,
            overview=dict(
                idx=idx.tolist(),
                t=self.ts[idx].tolist(),
                c=np.round(self.ohlc[idx, 3], 2).tolist(),
                eq=np.round(self.eq[idx], 1).tolist()))

    def day(self, i0: int):
        i0 = int(max(0, min(i0, self.n - DAY)))
        i1 = i0 + DAY
        sl = slice(i0, i1)
        bars = dict(
            i0=i0,
            t=self.ts[sl].tolist(),
            o=np.round(self.ohlc[sl, 0], 2).tolist(),
            h=np.round(self.ohlc[sl, 1], 2).tolist(),
            l=np.round(self.ohlc[sl, 2], 2).tolist(),
            c=np.round(self.ohlc[sl, 3], 2).tolist(),
            p=np.round(self.pa[sl], 4).tolist(),
            q=self.pos[sl].astype(int).tolist())
        keep = [t for t in self.trades if t["ei"] < i1 and t["xi"] >= i0]
        return dict(bars=bars, trades=keep)


# ---------------------------------------------------------------- http layer
STORE: Store | None = None

HTML = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>HGB trade viewer</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
 :root{--win:#008300;--loss:#e34948;--prob:#2a78d6;--ink:#0b0b0b;--gray:#52514e;
       --surf:#fcfcfb;--edge:#d5d4d0}
 body{margin:0;padding:14px 18px;background:var(--surf);color:var(--ink);
      font:14px/1.5 "PingFang TC","Heiti TC",sans-serif}
 h1{font-size:16px;margin:0 0 2px}
 #stats{color:var(--gray);font-size:12.5px;margin-bottom:10px}
 .row{display:flex;gap:8px;align-items:center;margin:10px 0 4px;flex-wrap:wrap}
 .row b{font-size:13px}
 button,select{font:12.5px "PingFang TC",sans-serif;padding:4px 10px;
      border:1px solid var(--edge);border-radius:6px;background:#fff;cursor:pointer}
 button:hover{border-color:var(--gray)}
 #jump{border-color:var(--prob);color:var(--prob);font-weight:600}
 .lbl{color:var(--gray);font-size:12.5px}
 .chart{border:1px solid var(--edge);border-radius:8px}
 #ov{height:120px}#dayc{height:320px}#prob{height:110px}#hour{height:300px}
 #legend{color:var(--gray);font-size:12px;margin-top:2px}
</style></head><body>
<h1 id="title">HGB 兩階段模型 — 進出場互動檢視</h1>
<div id="stats">載入中…</div>

<div class="row"><b>全景（點擊跳轉）</b><span class="lbl">灰=Close、藍=累計淨損益 bps；▼=目前 24h 視窗</span></div>
<div id="ov" class="chart"></div>

<div class="row">
 <b>24 小時視窗</b>
 <button id="jump">🎲 隨機跳轉</button>
 <button id="prevd">◀ 前一天</button>
 <button id="nextd">後一天 ▶</button>
 <button id="dense">回最密集</button>
 <span class="lbl" id="daylbl"></span>
</div>
<div id="dayc" class="chart"></div>
<div id="prob" class="chart"></div>
<div id="legend">▲/▼=進場（綠=淨賺、紅=淨虧） ○=出場（標注淨損益 bps）｜下欄：藍線 P(move)、虛線 0.5 門檻、±1 色塊=持倉方向</div>

<div class="row">
 <b>1 小時超放大</b><span class="lbl">（由上方 24h 已載入資料切片，不重新請求）</span>
 <button id="prevh">◀ 前一小時</button>
 <select id="hsel"></select>
 <button id="nexth">後一小時 ▶</button>
 <span class="lbl">也可直接點擊 24h 圖選小時</span>
 <span class="lbl" id="hourlbl"></span>
</div>
<div id="hour" class="chart"></div>

<script>
const WIN="#008300",LOSS="#e34948",PROB="#2a78d6",GRAY="#52514e",INK="#0b0b0b";
const OPT={layout:{background:{color:"#fcfcfb"},textColor:GRAY,fontSize:11},
 grid:{vertLines:{color:"#e8e7e3"},horzLines:{color:"#e8e7e3"}},
 timeScale:{timeVisible:true,secondsVisible:false,borderColor:"#d5d4d0"},
 rightPriceScale:{borderColor:"#d5d4d0"},crosshair:{mode:0}};
const $=id=>document.getElementById(id);
let META=null,DAYBUF=null,HOUR=0,syncing=false;

const ovC=LightweightCharts.createChart($("ov"),OPT);
const ovLine=ovC.addLineSeries({color:GRAY,lineWidth:1,priceLineVisible:false});
const ovEq=ovC.addLineSeries({color:PROB,lineWidth:1,priceScaleId:"eq",priceLineVisible:false});
const dayC=LightweightCharts.createChart($("dayc"),OPT);
const dayS=dayC.addCandlestickSeries({upColor:WIN,downColor:LOSS,
 borderUpColor:WIN,borderDownColor:LOSS,wickUpColor:WIN,wickDownColor:LOSS});
const prC=LightweightCharts.createChart($("prob"),OPT);
const prS=prC.addLineSeries({color:PROB,lineWidth:1,priceLineVisible:false});
prS.createPriceLine({price:.5,color:INK,lineWidth:1,lineStyle:2,title:"0.5"});
const posS=prC.addHistogramSeries({priceScaleId:"pos",base:0});
prC.priceScale("pos").applyOptions({scaleMargins:{top:.1,bottom:.1}});
const hrC=LightweightCharts.createChart($("hour"),OPT);
const hrS=hrC.addCandlestickSeries({upColor:WIN,downColor:LOSS,
 borderUpColor:WIN,borderDownColor:LOSS,wickUpColor:WIN,wickDownColor:LOSS});

// keep the 24h price pane and the P(move) pane on the same time axis
function sync(a,b){a.timeScale().subscribeVisibleLogicalRangeChange(r=>{
 if(syncing||!r)return;syncing=true;b.timeScale().setVisibleLogicalRange(r);syncing=false;});}
sync(dayC,prC);sync(prC,dayC);

const fmt=t=>new Date(t*1000).toISOString().slice(0,16).replace("T"," ");
function markers(trades,withText){
 const m=[];
 for(const t of trades){
  const col=t.net>0?WIN:LOSS;
  m.push({time:t.et,position:t.sgn>0?"belowBar":"aboveBar",color:col,
          shape:t.sgn>0?"arrowUp":"arrowDown"});
  m.push({time:t.xt,position:"aboveBar",color:col,shape:"circle",
          text:withText?(t.net>0?"+":"")+t.net.toFixed(0):""});
 }
 return m.sort((a,b)=>a.time-b.time);
}

async function loadMeta(){
 META=await (await fetch("/api/meta")).json();
 $("title").textContent=`HGB 兩階段模型（h=${META.h}、c=${META.c_bps}bps、fold ${META.fold}）— 進出場互動檢視`;
 const s=META.stats;
 $("stats").textContent=`${META.symbol}｜測試窗 ${fmt(META.t0)} ~ ${fmt(META.t1)} UTC（${META.n.toLocaleString()} bars，後端按 24h 視窗供應）｜序列交易 ${s.n_trades} 筆、毛勝率 ${(s.winrate*100).toFixed(1)}%、毛利均 ${s.mean_gross>0?"+":""}${s.mean_gross}bps、淨均 ${s.mean_net>0?"+":""}${s.mean_net}bps/筆（成本 ${META.cost_bps}bps）`;
 ovLine.setData(META.overview.t.map((t,i)=>({time:t,value:META.overview.c[i]})));
 ovEq.setData(META.overview.t.map((t,i)=>({time:t,value:META.overview.eq[i]})));
 ovC.timeScale().fitContent();
 ovC.subscribeClick(p=>{if(!p.time)return;
  const i=nearestIdx(p.time);loadDay(i-Math.floor(META.day/2));});
 const sel=$("hsel");
 for(let i=0;i<24;i++){const o=document.createElement("option");
  o.value=i;o.textContent=String(i).padStart(2,"0")+":00";sel.appendChild(o);}
 await loadDay(META.densest_i0);
}
function nearestIdx(t){
 const T=META.overview.t;let lo=0,hi=T.length-1;
 while(lo<hi){const m=(lo+hi)>>1;T[m]<t?lo=m+1:hi=m;}
 return META.overview.idx[lo];
}

async function loadDay(i0){
 DAYBUF=await (await fetch("/api/day?i0="+Math.round(i0))).json();
 const b=DAYBUF.bars;
 dayS.setData(b.t.map((t,i)=>({time:t,open:b.o[i],high:b.h[i],low:b.l[i],close:b.c[i]})));
 dayS.setMarkers(markers(DAYBUF.trades,false));
 prS.setData(b.t.map((t,i)=>({time:t,value:b.p[i]})));
 posS.setData(b.t.map((t,i)=>({time:t,value:b.q[i],
  color:b.q[i]>0?"rgba(0,131,0,.35)":b.q[i]<0?"rgba(227,73,72,.35)":"rgba(0,0,0,0)"})));
 dayC.timeScale().fitContent();
 const nets=DAYBUF.trades.map(t=>t.net);
 const w=nets.filter(x=>x>0).length;
 $("daylbl").textContent=`${fmt(b.t[0])} ~ ${fmt(b.t[b.t.length-1])} UTC｜${DAYBUF.trades.length} 筆（淨勝 ${w}/${DAYBUF.trades.length}）`;
 ovLine.setMarkers([{time:b.t[0],position:"aboveBar",color:PROB,shape:"arrowDown",text:"24h"}]);
 setHour(0);
}

function setHour(h){
 HOUR=Math.max(0,Math.min(23,h));
 $("hsel").value=HOUR;
 const b=DAYBUF.bars,a=HOUR*60,z=Math.min(a+60,b.t.length);
 hrS.setData(b.t.slice(a,z).map((t,i)=>({time:t,open:b.o[a+i],high:b.h[a+i],low:b.l[a+i],close:b.c[a+i]})));
 const t0=b.t[a],t1=b.t[z-1];
 const tr=DAYBUF.trades.filter(t=>(t.et>=t0&&t.et<=t1)||(t.xt>=t0&&t.xt<=t1));
 hrS.setMarkers(markers(tr,true));
 hrC.timeScale().fitContent();
 $("hourlbl").textContent=`${fmt(t0)} ~ ${fmt(t1)} UTC｜${tr.length} 筆（進場或出場落在本小時）`;
}
dayC.subscribeClick(p=>{if(!p.time||!DAYBUF)return;
 setHour(Math.floor((p.time-DAYBUF.bars.t[0])/3600));});

$("jump").onclick=()=>loadDay(Math.floor(Math.random()*(META.n-META.day)));
$("prevd").onclick=()=>loadDay(DAYBUF.bars.i0-META.day);
$("nextd").onclick=()=>loadDay(DAYBUF.bars.i0+META.day);
$("dense").onclick=()=>loadDay(META.densest_i0);
$("prevh").onclick=()=>setHour(HOUR-1);
$("nexth").onclick=()=>setHour(HOUR+1);
$("hsel").onchange=e=>setHour(+e.target.value);
loadMeta();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                       # quiet
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/meta":
            self._json(STORE.meta())
        elif u.path == "/api/day":
            q = parse_qs(u.query)
            self._json(STORE.day(int(q.get("i0", ["0"])[0])))
        else:
            self.send_error(404)


def main():
    global STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=30, choices=[1, 5, 30, 60, 240])
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--port", type=int, default=8752)
    ap.add_argument("--rebuild", action="store_true",
                    help="refit HGB and overwrite the prediction cache")
    args = ap.parse_args()

    STORE = Store(args.fold, args.h, args.rebuild)
    s = STORE.stats
    print(f"[ready] fold={args.fold} h={args.h} trades={s['n_trades']} "
          f"mean_net={s['mean_net']:+.2f}bps", flush=True)
    print(f"[serve] http://127.0.0.1:{args.port}  (Ctrl-C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
