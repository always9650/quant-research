# research_tree — btcusdt_1min_exit_oracle

```
RL 重啟方向:角色 2 gated executor（R-TH01 叢集內出場決策）
└── 零 fit 零訓練 oracle 預檢（本 campaign,2026-07-21,一日內結案）
    ├── design FROZEN（bda09a3,裁決點 A–L 全預設）
    │   ├── A: W=60 主 / 240 敏感度;rule universe 同窗對齊
    │   ├── B: episode=R-TH01 τ* [0.700,0.480,0.620,0.600] 叢集首 bar
    │   ├── C: 雙格 bracket(Close 觸發共用;悲觀=觸發 bar worst-in-bar)
    │   ├── D: 92 檔 rule 網格 literal(F1×4/F2×12/F3×70/F4×6)
    │   ├── E: A/B 選驗分離(56780/1440/56780,inner-val 內部)
    │   ├── F: null(a) vol-matched 十分位 + capacity 對照(seed 20260721)
    │   ├── K1: SL-f1 受控 test 唯讀例外(崩跌段在 f1 test 面)
    │   └── L: MIN_CLU=50
    ├── smoke 6/6(n_clu/net_clu 錨 4+4、Δ=100、frozen identity 0.00e+00)
    ├── main:oracle+92 rules+sizing
    │   ├── ORACLE prem B med₄:U60 opt +34.51/pess +30.79
    │   ├── rule_best[U60]=ts60(=frozen,prem≡0;緊停損 −10bps 墊底)
    │   └── rule_best[U240]=tp100_slinf_T240(+11.14,亦在 null 內)
    ├── null:200 draws × 2 arms
    │   ├── volmatch p50 +34.32 ≈ real +34.51(p95 +37.26)
    │   ├── capacity p95 +30.71(假 GO 帶;vol-selection premium +6.55)
    │   └── √W 縮放:34.51×2=69.0 ≈ U240 real +68.45
    ├── slf1(K1):frozen≡R-TH01 net_clu 4/4;SL 救 f1 至 +1.10 但
    │   worst-other −16.22;13/39 檔 f1>0 全傷其他折
    ├── sizing 先驗:ρ 3/4 折為負,Δbps 不穩 → p_side sizing 軸偏死
    └── 判定:guard 觸發 → 出場軸紙上死(L-XO01)
        ├── RL 角色 2 取消立案(第三度 NoGo,零算力)
        ├── rule 無升級(h60 Close 維持唯一基線)
        └── 前進:L2 執行裁決(計價縫隙,非決策軸)/ 新模態 oracle-MI
```
