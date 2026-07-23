# design_supp.md — 記名補充輪(選項 c,2026-07-23,用戶指示執行)

**狀態:FROZEN(commit 即凍結;兩讀數合併為單一 test 消耗事件,
規則預註冊、零選擇回饋)**

## C1:s1t test 讀數補齊(Q1 / mean / hit)

- s1t 預註冊 readout 原文為「叢集 med/Q1/mean」但實作僅落 med;
  本讀數補齊**同一批 entries**(同 τ literal、同 12 錨定重生 fits)
  的 Q1 / mean / hit(方向命中率),不新增任何選擇;
- **bit-identical 錨(硬性)**:per (問題×折×臂) 之 n_clu 與 med
  必須與 `results_s1t.tsv` literal 逐位重合,否則 abort;
- gate 禁用:Q1/mean 只入報告敘述,不改 R-XT01 任何判定。

## C2:方向軸高容量操作點 — 一次性 test 驗證(新記錄件候選 R-DC01)

ortho 輪副產品的正式驗證:R-TH01 min-τ 部署點切尾太深;純方向
score 在 XT 等容量處 inner-val 去重 med +12.6~+18.9。規則:

- **容量錨 = DEF2×240 的 XT 選中 bar 數 per fold**(唯一 4/4 折
  cell;literal [7957, 11405, 445, 1372],由 τ*_XT 確定性導出,
  無新自由度);
- **τ_dir^cap_f** = inner-val 流(npz `p_iv`)上使 live 選中 bar
  數 ≤ 容量錨的最小 p_side 門檻(確定性;per fold);
- **test 讀取**:τ_dir^cap_f 以**絕對座標**套 npz `p` test 流
  (R-TH01 三面同框協定的部署語意;映射誤差 med|E|≈0.075 已知,
  ±0.01 鄰點雙報作穩健性);叢集去重、h60 Close、mk2/tk10、
  med/Q1/mean/hit、vol-matched off-selected null(200 draws,
  seed 20260725 家族)+ capacity-only 對照;
- **判準(預註冊)**:4 折有效且 med-over-folds @mk2 > 0 且
  > vm null p99(p95 灰帶)→ **R-DC01 立案(記錄件,不加冕)**;
  否則記錄 NoGo(ortho 副產品為 inner-val 幻象/映射誤差吃掉);
- 零 fit(npz 流消費);test 消耗 = 本單次讀取,closure 記名。

## 紀律

工具 `gbdt_extremum_probe.py --stage supp`(單 stage 完成 C1+C2,
單次消耗強制:`results_supp*.tsv` 存在即拒跑;pre-flight 於 TSV
建立前);/worktree;TSV = results_supp_s1tq.tsv(C1)/
results_supp_dc.tsv(C2);commit 分層 design/code/results/docs。
