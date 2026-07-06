# tw_regime_conditioning — Research Tree

Root（繼承 baseline.md §B/§C + dist_stable/universe_gate 終態）：
L1 池死（L-UG01~04）、L2 唯一強槓桿撞 0.807 floor（殘餘 = vol-regime 擴散漂移）、
L3 弱、漂移主體 = 全市場 within-name regime 非穩態 → 唯一未否證資料集軸 =
regime-conditioning（顯式條件化 z，within-state 檢驗 A–D）。設計見 [rc_design.md](rc_design.md)。

```
ROOT regime-conditioning（981 檔衛生池、日線 v3、train-internal、test 凍結保護）
├─✗ T001 | z 條件化改善 within-state P(x) 穩定性？ | 三候選全非槓桿：mkt 條件化反銳化漂移(0.81→0.85/0.86,≈shuffled-z null)、sym=純null(+0.004)；full109 機制 cell 證離散態吸收不了連續水位漂移；C 預警 run len 4-11天 | GateFail → [report](reports/rc_001.md)
├─⌛ T002 | P(y|x,z) 是否比 P(y|x) 穩（A/B 邏輯獨立）？ | mi stage 執行中 | → rc_002
```
