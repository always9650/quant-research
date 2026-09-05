"""Dev-only (< 2024-12-11) W1 calendar-daily net series (sign r168, reb 24h, U9, maker 2bps) for event alignment."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT=Path('~/Documents/RLHF_Quant'); sys.path.insert(0,str(ROOT))
from tools.universal_probe.tsmom_scan import UNIVERSE9, load_close
DEV_END=pd.Timestamp('2024-12-11'); L168=42; H=6; MAKER=0.0002
rows=[]
for s in UNIVERSE9:
    c=load_close(s,'4hour'); c=c[c.index<DEV_END]; a=c.to_numpy(); n=len(a)
    reb=np.arange(L168, n-H, H); sig=np.sign(a[reb]-a[reb-L168]); fwd=a[reb+H]/a[reb]-1
    prev=np.r_[0,sig[:-1]]; net=sig*fwd-np.abs(sig-prev)*MAKER
    rows.append(pd.DataFrame(dict(sym=s, ts=c.index[reb], net=net, gross=sig*fwd)))
d=pd.concat(rows); d['day']=d.ts.dt.floor('D')
daily=d.groupby('day').agg(net=('net','mean'), gross=('gross','mean'), n=('sym','size'))
daily.to_csv(ROOT/'autoresearch/event_news_probe/w1_daily_dev.tsv', sep='\t')
print(daily.index.min(), daily.index.max(), len(daily), 'Sharpe', daily.net.mean()/daily.net.std()*np.sqrt(365))
