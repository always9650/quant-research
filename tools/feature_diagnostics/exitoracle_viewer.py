"""Read-only viewer for the exit_oracle campaign (L-XO01, closed) —
real signal-cluster episodes vs one vol-matched null draw, side by side.

Everything numeric is imported from the FROZEN probes (zero re-implementation,
zero fit, zero writes):
  * gbdt_execdom_probe  (x10): v3_arr (cols 0..4 = Date epoch s, O, H, L, C),
    load_npz (p_iv/r_iv/pos_iv held-out inner-val stream), coord_streams.
  * gbdt_exitoracle_probe (xo): fold_entries (cluster-first-bar entries at
    tau*), episode_paths (signed close path, bps), trailing_rv, TAU_STAR,
    A_LEN / B_START / NULL_SEED / H_FROZEN / N_VOL_BINS.

Episode convention (U60, optimistic grid, half=B — the rows this viewer
must reproduce from results_oracle.tsv):
  entry  = cluster-first-bar Close_t          (real: p_side >= tau*;
                                               null: vol-matched off-signal)
  frozen = Close_{t+60}                        -> lrc[:, 59]
  oracle = best Close within u in [1, 60]      -> lrc[:, :60].max(axis=1)
  premium (bps, cost-invariant) = oracle - frozen, per episode.
Startup asserts the per-fold REAL premium medians against the frozen TSV
literals (f0 +35.83 / f1 +38.22 / f2 +24.11 / f3 +33.19); any mismatch is
a data-access bug, refuse to serve.

Null draw: ONE representative vol-matched draw per fold (viewer only; the
campaign's 200-draw distribution lives in results_null.tsv). Construction
mirrors xo.stage_null decision F verbatim — pool = non-live B-half bars,
stratified by trailing-RV deciles of the real entries, count-matched,
sides ~ Bernoulli(real long_frac) — under a fresh rng seeded NULL_SEED per
fold (stage_null threads one rng across folds, so folds >0 see different
but same-law draws here).

Usage:
    uv run python tools/feature_diagnostics/exitoracle_viewer.py \
        [--port 8753] [--check]
    # then open http://127.0.0.1:8753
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3      # frozen: FOLDS, _f formatter
import gbdt_execdom_probe as x10    # frozen: v3_arr, load_npz, coord_streams
import gbdt_exitoracle_probe as xo  # frozen: episodes, null recipe, literals

# results_oracle.tsv (U60, opt, half=B) prem_med literals — startup anchors
PREM_MED_ANCHOR = {0: "+35.83", 1: "+38.22", 2: "+24.11", 3: "+33.19"}

DAY = 1440                          # 24h lazy window (bars)
OVERVIEW_STEP = 40
H = xo.H_FROZEN                     # 60


def build_episodes(pos_e, side, lrc, pos0, ts, close):
    """Per-episode dicts + premium vector from a signed close path lrc
    (bps, optimistic grid). Indices are relative to the fold's extended
    price buffer (pos0 = first inner-val absolute row)."""
    n = len(pos_e)
    u_or = lrc[:, :H].argmax(axis=1) + 1          # oracle exit bar offset
    fz = lrc[:, H - 1]
    orc = lrc[np.arange(n), u_or - 1]
    prem = orc - fz
    eps = []
    for i in range(n):
        ei = int(pos_e[i] - pos0)
        eps.append(dict(
            ei=ei, side=int(side[i]),
            et=int(ts[ei]), ep=round(float(close[ei]), 2),
            ft=int(ts[ei + H]), fp=round(float(close[ei + H]), 2),
            ot=int(ts[ei + int(u_or[i])]),
            op=round(float(close[ei + int(u_or[i])]), 2),
            u=int(u_or[i]), fz=round(float(fz[i]), 2),
            prem=round(float(prem[i]), 2)))
    return eps, prem


def null_first_draw(arr, pos_iv, live, posB, sideB):
    """First vol-matched draw, xo.stage_null decision-F construction
    verbatim (fresh rng seeded NULL_SEED for this fold)."""
    bars = pos_iv[xo.B_START:]
    off = ~live[xo.B_START:]                      # off-signal pool
    idx_real = np.searchsorted(bars, posB)
    assert np.array_equal(bars[idx_real], posB)
    rv = xo.trailing_rv(arr, bars)
    rv_real = rv[idx_real]
    edges = np.quantile(rv_real, np.linspace(0.1, 0.9, xo.N_VOL_BINS - 1))
    counts = np.bincount(np.searchsorted(edges, rv_real),
                         minlength=xo.N_VOL_BINS)
    bin_all = np.searchsorted(edges, rv)
    pools = [np.flatnonzero(off & (bin_all == i) & np.isfinite(rv))
             for i in range(xo.N_VOL_BINS)]
    long_frac = float((sideB > 0).mean()) if len(sideB) else 0.5
    rng = np.random.default_rng(xo.NULL_SEED)
    parts = [rng.choice(pool, size=cnt, replace=len(pool) < cnt)
             for cnt, pool in zip(counts, pools)
             if cnt > 0 and len(pool) > 0]
    idx = np.concatenate(parts)
    sides = np.where(rng.random(len(idx)) < long_frac, 1, -1)
    order = np.argsort(idx)                       # chronological markers
    return bars[idx][order], sides[order].astype(np.int64), long_frac


class FoldStore:
    """One fold's read-only display state (built once at startup)."""

    def __init__(self, arr, k):
        self.k = k
        z = x10.load_npz(H, k)
        pos_e, side, half, (pos_iv, live, _sgn) = xo.fold_entries(z, k)
        self.pos0 = int(pos_iv[0])
        self.n = len(pos_iv)                      # 115,000
        self.n_ext = self.n + H                   # B-tail exits reach purge
        raw = np.asarray(arr[self.pos0:self.pos0 + self.n_ext, 0:5],
                         dtype=np.float64)
        self.ts = raw[:, 0].astype(np.int64)
        self.close = raw[:, 4]

        _sc, _sg, ps = x10.coord_streams(z["p_iv"])
        self.ps = np.concatenate([ps, np.full(H, np.nan)])
        live_ext = np.concatenate([live, np.zeros(H, bool)])
        rel = np.arange(self.n_ext)
        in_b = (rel >= xo.B_START) & (rel < self.n)
        # band: 0 none / 1 live signal bar / 2 off-signal pool bar (B only)
        self.band = np.where(live_ext, 1, np.where(in_b, 2, 0)).astype(int)
        # zone: 0 A / 1 A-B purge / 2 B / 3 outer-purge tail
        self.zone = np.where(rel < xo.A_LEN, 0,
                             np.where(rel < xo.B_START, 1,
                                      np.where(rel < self.n, 2, 3)))

        mB = half == "B"
        posB, sideB = pos_e[mB], side[mB]
        lrc, _ = xo.episode_paths(arr, posB, sideB, w=H)
        self.real, prem = build_episodes(posB, sideB, lrc, self.pos0,
                                         self.ts, self.close)
        self.real_prem_med = float(np.median(prem))
        got = g3._f(self.real_prem_med, 2)
        assert got == PREM_MED_ANCHOR[k], \
            f"f{k} real prem_med {got} != TSV literal {PREM_MED_ANCHOR[k]}"

        posN, sideN, self.long_frac = null_first_draw(
            arr, pos_iv, live, posB, sideB)
        lrcN, _ = xo.episode_paths(arr, posN, sideN, w=H)
        self.null, premN = build_episodes(posN, sideN, lrcN, self.pos0,
                                          self.ts, self.close)
        self.null_prem_med = float(np.median(premN))

        first_ei = self.real[0]["ei"] if self.real else xo.B_START
        self.default_i0 = int(max(0, min(first_ei - DAY // 3,
                                         self.n_ext - DAY)))

    def meta(self):
        idx = np.arange(0, self.n_ext, OVERVIEW_STEP)
        return dict(
            symbol="BTCUSDT 1MIN", fold=self.k, h=H,
            tau=xo.TAU_STAR[self.k], n=self.n, n_ext=self.n_ext, day=DAY,
            a_len=xo.A_LEN, b_start=xo.B_START,
            t0=int(self.ts[0]), t1=int(self.ts[-1]),
            default_i0=self.default_i0,
            stats=dict(
                n_real=len(self.real), n_null=len(self.null),
                real_prem_med=round(self.real_prem_med, 2),
                null_prem_med=round(self.null_prem_med, 2),
                long_frac=round(self.long_frac, 3)),
            overview=dict(
                idx=idx.tolist(),
                t=self.ts[idx].tolist(),
                c=np.round(self.close[idx], 2).tolist(),
                z=self.zone[idx].tolist()))

    def day(self, i0):
        i0 = int(max(0, min(i0, self.n_ext - DAY)))
        sl = slice(i0, i0 + DAY)
        bars = dict(
            i0=i0,
            t=self.ts[sl].tolist(),
            c=np.round(self.close[sl], 2).tolist(),
            p=[round(v, 4) if np.isfinite(v) else None
               for v in self.ps[sl]],
            b=self.band[sl].tolist())
        i1 = i0 + DAY
        keep = lambda eps: [e for e in eps
                            if e["ei"] < i1 and e["ei"] + H >= i0]
        return dict(bars=bars, real=keep(self.real), null=keep(self.null))


# ---------------------------------------------------------------- http layer
STORES: dict[int, FoldStore] = {}

HTML = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>exit_oracle viewer</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
 :root{--win:#008300;--loss:#e34948;--null:#2a78d6;--gold:#d4a017;
       --ink:#0b0b0b;--gray:#52514e;--surf:#fcfcfb;--edge:#d5d4d0}
 body{margin:0;padding:14px 18px;background:var(--surf);color:var(--ink);
      font:14px/1.5 "PingFang TC","Heiti TC",sans-serif}
 h1{font-size:16px;margin:0 0 2px}
 #stats{color:var(--gray);font-size:12.5px;margin-bottom:10px}
 .row{display:flex;gap:8px;align-items:center;margin:10px 0 4px;flex-wrap:wrap}
 .row b{font-size:13px}
 button,select{font:12.5px "PingFang TC",sans-serif;padding:4px 10px;
      border:1px solid var(--edge);border-radius:6px;background:#fff;cursor:pointer}
 button:hover{border-color:var(--gray)}
 #jump{border-color:var(--null);color:var(--null);font-weight:600}
 .lbl{color:var(--gray);font-size:12.5px}
 .chart{border:1px solid var(--edge);border-radius:8px}
 #ov{height:120px}#prob{height:120px}
 #daywrap{position:relative}
 #dayc{height:360px}
 #corner{position:absolute;top:8px;right:70px;z-index:5;background:rgba(252,252,251,.92);
      border:1px solid var(--edge);border-radius:6px;padding:4px 10px;
      font-size:12.5px;line-height:1.6}
 #corner .r{color:var(--gold);font-weight:600}
 #corner .n{color:var(--null);font-weight:600}
 #tip{min-height:20px;color:var(--ink);font-size:12.5px;margin-top:2px}
 #legend{color:var(--gray);font-size:12px;margin-top:2px}
</style></head><body>
<h1 id="title">exit_oracle — 真實訊號叢集 vs vol-matched null（唯讀檢視）</h1>
<div id="stats">載入中…</div>

<div class="row">
 <b>fold</b><select id="fsel"><option>0</option><option>1</option><option>2</option><option>3</option></select>
 <b>全景（點擊跳轉）</b>
 <span class="lbl">背景：灰=A 段、紅=A-B purge、綠=B 段（null pool 所在）；▼=目前 24h 視窗</span>
</div>
<div id="ov" class="chart"></div>

<div class="row">
 <b>24 小時視窗</b>
 <button id="jump">🎲 隨機跳轉（B 段）</button>
 <button id="prevd">◀ 前一天</button>
 <button id="nextd">後一天 ▶</button>
 <button id="bseg">回 B 段起點</button>
 <span class="lbl" id="daylbl"></span>
</div>
<div id="daywrap">
 <div id="dayc" class="chart"></div>
 <div id="corner">真實 prem_med <span class="r" id="rpm"></span> bps<br>
  null draw prem_med <span class="n" id="npm"></span> bps</div>
</div>
<div id="tip">（滑過標記可看 episode 明細）</div>
<div id="legend">真實叢集：▲綠/▼紅=進場（多/空）、灰■=frozen h60 出場、金●=oracle 最優出場（標注 premium bps）｜
 null：藍▲▼=進場、淺藍■=frozen、藍●=oracle｜背景：橘帶=live 訊號 bar（p_side≥τ*）、藍帶=off-signal 池 bar</div>

<div class="row"><b>p_side 副窗</b><span class="lbl">藍線=p_side（traded-class 機率）、黑虛線=τ*；與 24h 視窗同步</span></div>
<div id="prob" class="chart"></div>

<script>
const WIN="#008300",LOSS="#e34948",NUL="#2a78d6",GOLD="#d4a017",
      GRAY="#52514e",INK="#0b0b0b";
const ZONES=["rgba(120,120,120,.18)","rgba(227,73,72,.18)",
             "rgba(0,131,0,.10)","rgba(0,0,0,0)"];
const BANDS=["rgba(0,0,0,0)","rgba(240,165,0,.25)","rgba(42,120,214,.12)"];
const OPT={layout:{background:{color:"#fcfcfb"},textColor:GRAY,fontSize:11},
 grid:{vertLines:{color:"#e8e7e3"},horzLines:{color:"#e8e7e3"}},
 timeScale:{timeVisible:true,secondsVisible:false,borderColor:"#d5d4d0"},
 rightPriceScale:{borderColor:"#d5d4d0"},crosshair:{mode:0}};
const $=id=>document.getElementById(id);
let META=null,DAYBUF=null,TIP={},syncing=false;

const ovC=LightweightCharts.createChart($("ov"),OPT);
const ovZone=ovC.addHistogramSeries({priceScaleId:"bg",base:0,
 priceLineVisible:false,lastValueVisible:false});
ovC.priceScale("bg").applyOptions({visible:false,scaleMargins:{top:0,bottom:0}});
const ovLine=ovC.addLineSeries({color:GRAY,lineWidth:1,priceLineVisible:false});

const dayC=LightweightCharts.createChart($("dayc"),OPT);
const dayBand=dayC.addHistogramSeries({priceScaleId:"bg",base:0,
 priceLineVisible:false,lastValueVisible:false});
dayC.priceScale("bg").applyOptions({visible:false,scaleMargins:{top:0,bottom:0}});
const dayS=dayC.addLineSeries({color:INK,lineWidth:1,priceLineVisible:false});

const prC=LightweightCharts.createChart($("prob"),OPT);
const prS=prC.addLineSeries({color:NUL,lineWidth:1,priceLineVisible:false});
let tauLine=null;

function sync(a,b){a.timeScale().subscribeVisibleLogicalRangeChange(r=>{
 if(syncing||!r)return;syncing=true;b.timeScale().setVisibleLogicalRange(r);syncing=false;});}
sync(dayC,prC);sync(prC,dayC);

const fmt=t=>new Date(t*1000).toISOString().slice(0,16).replace("T"," ");
const sgn=v=>(v>0?"+":"")+v;

function epMarkers(eps,t0,t1,isNull){
 const m=[];
 for(const e of eps){
  const ce=isNull?NUL:(e.side>0?WIN:LOSS);
  if(e.et>=t0&&e.et<=t1)
   m.push({time:e.et,position:e.side>0?"belowBar":"aboveBar",color:ce,
           shape:e.side>0?"arrowUp":"arrowDown"});
  if(e.ft>=t0&&e.ft<=t1)
   m.push({time:e.ft,position:"aboveBar",color:isNull?"#9cc3ea":"#8a8987",
           shape:"square"});
  if(e.ot>=t0&&e.ot<=t1)
   m.push({time:e.ot,position:"aboveBar",color:isNull?"#5b9bd5":GOLD,
           shape:"circle",text:sgn(Math.round(e.prem))});
 }
 return m;
}

function tipText(e,kind){
 return `[${kind}] ${e.side>0?"多":"空"}｜進場 ${e.ep}（${fmt(e.et)}）｜`+
  `frozen h60 ${sgn(e.fz.toFixed(1))}bps → oracle u=${e.u}｜`+
  `premium ${sgn(e.prem.toFixed(1))}bps`;
}
function buildTip(){
 TIP={};
 const add=(t,s)=>{TIP[t]=TIP[t]?TIP[t]+"　‖　"+s:s;};
 for(const e of DAYBUF.real){const s=tipText(e,"真實");
  add(e.et,s);add(e.ft,s);add(e.ot,s);}
 for(const e of DAYBUF.null){const s=tipText(e,"null");
  add(e.et,s);add(e.ft,s);add(e.ot,s);}
}
dayC.subscribeCrosshairMove(p=>{
 if(p.time&&TIP[p.time])$("tip").textContent=TIP[p.time];
});

async function loadMeta(){
 META=await (await fetch("/api/meta?fold="+$("fsel").value)).json();
 const s=META.stats;
 $("title").textContent=`exit_oracle fold ${META.fold}（h=${META.h}、τ*=${META.tau.toFixed(3)}、U60 opt、half=B）— 真實叢集 vs vol-matched null`;
 $("stats").textContent=`${META.symbol}｜inner-val ${fmt(META.t0)} ~ ${fmt(META.t1)} UTC（${META.n.toLocaleString()} bars + ${META.n_ext-META.n} tail）｜真實 B episodes ${s.n_real}、null draw ${s.n_null}（long_frac ${s.long_frac}）｜premium = oracle − frozen（cost-invariant）`;
 $("rpm").textContent=sgn(s.real_prem_med.toFixed(2));
 $("npm").textContent=sgn(s.null_prem_med.toFixed(2));
 ovZone.setData(META.overview.t.map((t,i)=>({time:t,value:1,color:ZONES[META.overview.z[i]]})));
 ovLine.setData(META.overview.t.map((t,i)=>({time:t,value:META.overview.c[i]})));
 ovC.timeScale().fitContent();
 if(tauLine)prS.removePriceLine(tauLine);
 tauLine=prS.createPriceLine({price:META.tau,color:INK,lineWidth:1,
  lineStyle:2,title:"τ*="+META.tau.toFixed(3)});
 await loadDay(META.default_i0);
}
ovC.subscribeClick(p=>{if(!p.time)return;
 const i=nearestIdx(p.time);loadDay(i-Math.floor(META.day/2));});
function nearestIdx(t){
 const T=META.overview.t;let lo=0,hi=T.length-1;
 while(lo<hi){const m=(lo+hi)>>1;T[m]<t?lo=m+1:hi=m;}
 return META.overview.idx[lo];
}

async function loadDay(i0){
 DAYBUF=await (await fetch(`/api/day?fold=${META.fold}&i0=${Math.round(i0)}`)).json();
 const b=DAYBUF.bars;
 dayBand.setData(b.t.map((t,i)=>({time:t,value:1,color:BANDS[b.b[i]]})));
 dayS.setData(b.t.map((t,i)=>({time:t,value:b.c[i]})));
 const t0=b.t[0],t1=b.t[b.t.length-1];
 dayS.setMarkers(epMarkers(DAYBUF.real,t0,t1,false)
  .concat(epMarkers(DAYBUF.null,t0,t1,true)).sort((a,c)=>a.time-c.time));
 prS.setData(b.t.map((t,i)=>b.p[i]==null?{time:t}:{time:t,value:b.p[i]}));
 dayC.timeScale().fitContent();
 buildTip();
 $("daylbl").textContent=`${fmt(t0)} ~ ${fmt(t1)} UTC｜真實 ${DAYBUF.real.length} 筆、null ${DAYBUF.null.length} 筆（進出場落於本窗）`;
 ovLine.setMarkers([{time:t0,position:"aboveBar",color:NUL,shape:"arrowDown",text:"24h"}]);
 $("tip").textContent="（滑過標記可看 episode 明細）";
}

$("fsel").onchange=()=>loadMeta();
$("jump").onclick=()=>loadDay(META.b_start+Math.floor(Math.random()*(META.n-META.b_start-META.day)));
$("prevd").onclick=()=>loadDay(DAYBUF.bars.i0-META.day);
$("nextd").onclick=()=>loadDay(DAYBUF.bars.i0+META.day);
$("bseg").onclick=()=>loadDay(META.default_i0);
loadMeta();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                     # quiet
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
        q = parse_qs(u.query)
        if u.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/meta":
            self._json(STORES[int(q.get("fold", ["0"])[0])].meta())
        elif u.path == "/api/day":
            st = STORES[int(q.get("fold", ["0"])[0])]
            self._json(st.day(int(q.get("i0", ["0"])[0])))
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8753)
    ap.add_argument("--check", action="store_true",
                    help="build all folds + anchor asserts, then exit")
    args = ap.parse_args()

    t0 = time.time()
    arr = x10.v3_arr()
    for k in g3.FOLDS:
        st = FoldStore(arr, k)
        STORES[k] = st
        print(f"[fold {k}] real B={len(st.real)} "
              f"prem_med={st.real_prem_med:+.2f} == TSV anchor OK | "
              f"null draw n={len(st.null)} "
              f"prem_med={st.null_prem_med:+.2f} "
              f"(long_frac={st.long_frac:.3f})", flush=True)
    print(f"[ready] 4 folds built in {time.time() - t0:.0f}s "
          f"(read-only: no TSV/npz/npy writes)", flush=True)
    if args.check:
        return 0
    print(f"[serve] http://127.0.0.1:{args.port}  (Ctrl-C to stop)",
          flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
