# Research Tree — btcusdt_1min FOMC × macro

> 假設：FOMC 利率決議 → BTC 避險方向走勢。兩框架測：決議內容當特徵 / FOMC 當純時間錨。
> Gate 過才投 RL。詳見 [closure.md](closure.md)、[design.md](design.md)。

```
root: [v5 closure: OHLCV edge<成本；唯一出口=非 OHLCV cross-asset/macro 新模態]
  │
  └─✗ Phase 0  方向 CAR + permutation（依 hike/cut/hold 分組）| GateFail
        假設：FOMC 決議驅動 BTC 方向反應
        結果：intraday +19–47bps p=0.007–0.012 出帶，但去 2020–21 牛市翻負、median≈0、
              %pos 40–50%、逐年正負交替 → 方向 edge=regime 假象（L-FOMC01）
        → [report](reports/phase0_event_study.md)

  └─✗ Phase 0b  波動 RV / 順勢 / 避開（FOMC 當時間錨，不用決議內容）| GateFail
        假設：波動穩健→順勢可獲利 或 避開可清出預測力
        結果：RV=baseline 1.9–2.5×（77–82% 事件，穩健）；但順已實現突破 net<14bps 成本、
              去牛市翻負；避開=純風險縮減非 alpha（L-FOMC02）
        → [report](reports/phase0b_vol_study.md)

  └─✗ Phase 1  blackout overlay model-free A/B（net Sharpe）| GateFail
        假設：FOMC 窗強制空手改善 net Sharpe
        結果：ΔSharpe −0.027(full)/±0.01(ex-bull) 翻號=雜訊；窗佔 0.185%+自身成本抵消
              → 不值整合 RL；唯高槓桿尾險殘留正當性（L-FOMC03）
        → [report](reports/phase1_blackout_backtest.md)
```

## 狀態（CAMPAIGN CLOSED — GateFail）

- ✗ Phase 0/0b/1 一致：FOMC 唯一穩健事實=「2× 波動」，但波動無方向、overlay 打不過成本。
- ⛔ RL 整合：不投入（方向 edge 與 overlay 皆 GateFail）。
- → 下一方向：連續 macro（DXY/殖利率/funding，統計力遠勝 60 事件）；surprise 軸先驗勝率低。
