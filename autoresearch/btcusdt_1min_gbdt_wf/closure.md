# btcusdt_1min_gbdt_wf — Campaign 結案

> 日期：2026-07-09｜Verdict：**NoGo（0/15 cell 過預登記三重 gate；G3 經濟判準 15/15 全滅）**
> 單一 trial 收斂（T001）；設計凍結於 [design.md](design.md)，全數據 [gbdt_wf_results.tsv](gbdt_wf_results.tsv)，詳報 [reports/gbdt_wf_001.md](reports/gbdt_wf_001.md)

## 結論

「OHLCV 衍生特徵方向 rank-IC ~0.06 飽和」負結論在 v3 特徵 + walk-forward + 成本感知
標籤三修正下**精修如下**：

1. **h=1 組合天花板可破、但無經濟意義**：HGB composite（A/C 臂）rank IC +0.067 >
   best_single 0.044，4 折差值 Q1 > 0——saga 首次監督式組合跨折穩健勝單因子。但
   gross edge ~1bp/trade ≪ 10bps 成本（c=10bps 篩至 5.6k trades 仍 net −9.0），且
   h=1 語意即 bid-ask bounce。**h≥30 組合仍輸單因子**（bclass 4× 過擬合結構重現）。
2. **成本感知標籤不是槓桿**：c 5→10bps 僅改善 net ~0.4bps；門檻再寬 move 樣本歸零。
3. **結構 = activity 可預測（短 h）、direction 弱可預測（h≤60，mi_dir 峰值 h30
   +0.011 nats ≈ 1.6% ln2，過 null）、h=240 全死**——residual_vol_ic / T003 同構，
   「統計層活、經濟層死」第四次複現。
4. **stable-47 免費改善第四次複現（監督 composite 層）**：in-spec h=30/60 B 臂 47 維
   勝 A 臂 94 維（0.0815 vs 0.0628）；off-spec h=1/240 反轉——核心集不跨 horizon 泛化。
5. probe powered（posctrl ≈ ln2 全格）；direction null 帶 ±0.0009 nats 極緊。

## Lesson（L-GW01）

**walk-forward 內折 IC 水位與 frozen-test 年代不可直接比**：dev（2018-2021）best_single
h30 median 0.095 vs frozen test 0.0577——差異即 regime 漂移。凍結歷史數字只能當 context，
gate 基準必須同折重算（本設計預登記正確擋掉了假勝負）。

## RL / roadmap 影響

- **RL NoGo 不變**（根因 A：edge 經濟量級）。三項方法學修正窮盡後，OHLCV 單標的
  監督端無殘餘未證偽格子；backlog 的長窗延伸（RSI_256+）先驗再降（h=240 方向已死），
  不建議投入。唯一前進 = 新資料模態過 oracle-MI gate（roadmap Tier 1 不變）。
- frozen test 未消費；`Datas/BTCUSDT_1min_v3.npy` cache 未動；無程式碼影響
  （新增獨立工具 `gbdt_wf_probe.py` / `gbdt_wf_gate.py`，零耦合）。
