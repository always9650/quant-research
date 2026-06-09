# Cross-Asset Campaign — Design / Handoff

> 衍生自 `btcusdt_1min_mcts_v5_bigwindow` closure（2026-06-09）。前 campaign 結論：單一標的
> OHLCV 衍生方向 edge 結構性 NoGo，但 **cross-sectional 跨標的橫斷面是第一個真實新訊號**
> （gate 006b：MI_LB walk-forward 0.0136→0.035 翻倍；gate 006c：augmented+信心門檻 net −1.2 /
> 15% coverage = 距破成本牆一哩）。本 campaign **聚焦把這道裂縫推過 net>0**。

## 起點（已驗證事實，勿重測）

- BTC v5 + 18 個 CS 特徵（core5={BTC,ETH,BNB,XRP,ADA} 對齊 BTC 網格 + ffill）→ walk-forward
  eval BTC valid：MI_LB 翻倍、net −88→−64、augmented+gate τ=0.7 net −1.2（15% cov）。
- **增益在「校準/何時別交易」非方向**（gross 平）→ 要破牆須**抬升 gross edge**（信心門檻已榨乾校準）。
- net Sharpe **leverage-invariant** → 降 leverage 不解；唯 gross↑ 或 cost↓。
- 工具就緒：`tools/mcts_oracle/{cross_sectional_probe,confidence_gate_xsec}.py`（已含 CS build +
  walk-forward A/B + τ-sweep）。序列聯合 gate 方法學（Barber–Agakov MI 下界 + 經濟天花板 + 信心門檻）。

## 目標

augmented+gate τ≈0.7 的 **net −1.2 → 穩健 net>0（coverage>10%, IQR 不跨 0）**，先過離線 gate
再投 RL。

## Phase A — 加深 CS 抬 gross（離線 gate，不訓練）

逐一加、走序列聯合 gate 比 ΔMI_LB / Δgross / Δnet（單變因；沿用 `cross_sectional_probe.py` 擴充）：

1. **擴大 universe**：core5 → 7-10 標的（+TRX/DOGE/SOL/AVAX/ETH...，依 dev 期重疊裁切），
   橫斷面統計更穩。
2. **beta-adjusted RelStr**：剔除 BTC-beta 後的純 alpha（rolling regression residual），分離
   「跟漲跌」與「相對 alpha」。
3. **per-symbol lead-lag**：非僅 basket 平均；每個 symbol 的滯後報酬當獨立特徵（k 細掃 1..30），
   找哪個標的領先 BTC。
4. **橫斷面 flow/vol proxy**：cross-sectional 成交量 burst、相關性 regime（Disp 已有，補 rolling corr）。

每步 gate 過（gross 抬升且 augmented+gate net 越接近/過 0）才保留。**目標把 τ=0.7 推過 0。**

## Phase B — 投 RL（gate 過才做）

- observation = BTC v5 + 保留的 CS 特徵；**slide_window 60**；network **d128 級**（前 campaign
  capacity sweep：d256 過擬合）。
- reward：bounded（raw_pnl 無界會爆 value_loss）；含**棄權/「不確定就 HOLD」機制**（augmented
  增益來自 FLAT 校準，RL 須能表達 abstention）。
- 對齊 rl_design_principles：P-RL-02（observation 已過 gate）、P-RL-10（edge 來源=cross-asset 已證）。

## 若 Phase A 加深後 gross 仍不升

- **cost 結構**：maker 0.0002 敏感度（net leverage-invariant、cost 線性 → 量化需多低成本）。
- **更外圈資料**：order book L2（imbalance/microprice）、on-chain（netflow/whale）。仍先過 gate。

## 飽和軸（繼承，勿重踩）

單一標的 OHLCV 一切變體（v5 窮盡）、容量（d128 已是 sweet-spot）、regime、pooling（只助泛化）、
殘差能量（方向死）。詳見 `../btcusdt_1min_mcts_v5_bigwindow/closure.md`。
