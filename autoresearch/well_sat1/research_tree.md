# Research Tree — well_sat1（W1 核心 + 段內衛星 overlay 跨 kline_freq；零訓練）

ROOT：2026-09-12～14 對話裁定「方向來自慢時鐘、時點來自執行層」後，用戶提問「W1 當主力、短訊號做小波動（衛星）」是否可行，要求跨 kline_freq 實測而非只看 1/5min。衛星定義為核心方向已知下的**固定規則 overlay**（PB 回檔加/減碼、BO 突破加/減碼，k×ATR 格點），量的是 **timing value**（實際 − 替身重跑 null），不是方向。spec 凍結 28fdf3b（design.md）。

├─✓ P0 | 1-min ↔ 4h 段對帳、TF 完整性、ATR 覆蓋 | 慣例 A（1-min Date = open time、4h 收盤落在 open s0−1 之 1-min bar）逐 bit 對帳 **19,916 / 19,978**；各 TF 可用段 19,759–19,933；ATR0/C0 中位 1min 9–15 bps → 4h 180–345 bps → [p0](reports/wsat1_p0_audit.md)
├─⚠ 儀器修正（執行中，判準結構不變）| (1) overlay 損益漏乘段方向 v（做空段符號反轉）→ 修正；(2) **預註冊 circular-shift null 對路徑相依規則有偏**——PB 的曝險份額是整段路徑的函數（回檔不回升 → 一直掛著），E[shift null] = E[on_share_i·ΣR_i] 在鞅下亦 ≠ drift×E[曝險]（修正前假 gate 14/84）→ 改為**替身重跑 null**（段內 iid / 1h-block shuffle 各 40 次，規則重跑）＋逐日跨幣 30 日 block bootstrap CI；合成 iid 漂移路徑驗證 excess≈0 → [p1 header](reports/wsat1_p1_overlay.md)
├─✗ P1 | 84 cells（4 臂 × 7 TF × 3 k）| **經濟 gate 0/84**；統計活 34/84 全在**減碼臂**（PB− 20/21、BO− 14/21）；PB+ 加碼臂 excess 於 7 TF × 3 k **全負且 CI 排除 0**（−6～−10 bps/段 @≤30min、−3～−6 @1–2h、−0.5～−2.9 @4h），代表格 PB 60min k1 逐年 8/8 同號；方向翻轉對照 excess 落自身 null 內 → **效應為 W1 方向條件性：對 168h 趨勢的回檔預示續跌**（wg9 sl_hit / L-AA01 inventory 同構）；減碼臂變現後 dnet_maker 全 ≤ +0.09、ΔSharpe 最高 +0.18（BO− 60/k1，年 4/8 幣 4/9 不穩）；1/5min 24 格 net 全負（P-1 ✓）；BO+ 2–4h net +1.3～+3.2 但 excess ≤ 0 = 純漂移曝險（≡ 加大核心倉位，非時點）；預測 P-2 反向、P-3 後半 ✓、P-4 字面反（reduce 臂 ΔSharpe +0.09～+0.18 非穩健）、P-5 ✓、P-6 不出水 → [p1](reports/wsat1_p1_overlay.md) · [supp](reports/wsat1_p1_supp.md)
└─○ P2 | 僅在 P-6 成立時開 | 不開 → [closure](closure.md)
