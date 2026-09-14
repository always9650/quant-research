# Research Tree — s6_maker1（S6 規則臂 × maker 成交模型；零訓練）

ROOT：09-14 方案表第 4 項——L-S6-01 的 8/8 判死是在 7 bps taker 座標；一般用戶 maker 2 bps 是否救回？不能把 7 換成 2 重算，要用 1-min 高低價模擬掛單成交（成交率 + 逆選擇）。spec 凍結 e6fa8bd。dev < 2024-12-11，零 frozen 讀取。

├─✓ 引擎 | 15min 規則（S6 scanner 逐字）→ 1-min 執行：T 次分鐘市價 7 bps；Mfb(τ) 訊號收盤價掛限價、τ 分鐘內穿越即成交 2 bps、否則市價；Mcx(τ) 未成交進場取消；逐分鐘權益含成交分鐘價差修正 → smoke（hammer T −1.05 / Mfb15 −0.89 / Mcx60 −1.03）
├─✗ P1 | BTC 10 臂 × 5 模型 | **全負**；成交率 87–91%（τ=15）；逆選擇 K 線 −3.7～−4.5 bps、sr −5.3、donch/zz −6.7～−7.9 → 有效成本 7–10 bps ≈ taker；T→Mfb ΔSharpe 在 ±0.2 內 → [p1](reports/s6m_p1_replay.md)
├─✗ P2 | U9 延伸 | 只有 kline_star（曝險 0.8%）符合延伸條件，9 幣 2 正 → 不過
└─○ 出水 | 無；gate 0/20；費率等級重開條件用盡 → [closure](closure.md)
