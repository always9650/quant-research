# tw_1min_actsizing — Closure（work-in-progress）

**Campaign**：h60 activity/vol-clustering 成分接 sizing/vol-targeting 軸（離線監督式，不投 RL）。
40 檔 1min v3 基底、train-internal 3 時折（pre-2022）。

## 預登記判定問題（結案時必答）

1. **(a)** activity/vol 對 trailing 類基線有無**真增量**（ΔMI_LB > null p95 且 ΔQLIKE 同向，
   非裸 IC/MI）？
2. **(b)** 增量的經濟 bound（Moreira-Muir 式 + TW 60bps + 換手率下界）是否過成本牆？
3. **(c)** sizing 軸在 TW 1min 是否就此關閉？
4. **(d)** 是否需要 `fill_before_normalize` 的 processor 級實作（僅部署級 GO 才立案）？

## Frozen 協定（預登記）

- T004 僅在 **H2 過 kill gate 且 H4 bound > 0** 時執行，一次。
- test（post-2022）= **同一 test 期第二次使用**（第一次 = ff T004；l3session 主動棄權），
  報告必須明示此限制。
- Frozen 內容：同 panel 對照 baseline-only vs baseline+stable101（勝出臂），指標
  ΔQLIKE + ΔMI_LB + 20-offset null + posctrl。

## 狀態

進行中（T001 起跑 2026-07-04）。
