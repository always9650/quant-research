# tw_1min_l3session — Closure（2026-07-04 結案）

**Campaign**：tw_1min_featfilter 後續——(A) L3 normalization 1min 原生重掃（含「rank 能否
救回 MS_BodyRatio_1/5」）；(B) per-session（去隔夜黏合）效應量測。40 檔 1min v3 基底、
train-internal 3 時折（pre-2022）。T001 L3 十一臂原生重掃 → T002 L2×L3 交互 9-cell →
T003 per-session 量測 → T004 frozen **未跑**（依預登記規則：邊際支配不值得 test 第二次接觸）。

## 預登記判定問題的答案

1. **L3 在 1min 的排序與日線不一致——反轉**。日線 rank 聯合 AUC 更差（0.900>0.807，
   PAPER §5.3）；1min rolling rank270/1350 聯合 AUC 反而遠低於 zscore100（0.788 vs
   0.917）。且 zscore 窗加長在 1min 退化（NaN 傳染：w≥270 使 body1 恆 0、body5 KL 爆到
   0.53）。L3 結論與 L2 一樣**不跨頻率**（L-FF01 的推廣）。
2. **rank 只部分救回（KL 0.372→0.03–0.08，含 min_periods gap-容忍成分）；真正的機制解是
   fill 順序**。`MS_BodyRatio_{p}` 零振幅窗產 NaN，processor「normalize→ffill→fillna(0)」
   把 NaN 變成隨活躍度漂移的 stale-fill run——**主漂移載體是 pipeline 產物，非本質 tick
   粒度**（修正 L-FF01 機制陳述）。「先補洞再 normalize」（prefill_zscore100）body1 KL
   0.372→0.0053、full-AUC 0.917→0.746、MI ≥ floor，**不砍特徵到達 ff 冠軍同一 frontier 點**。
   「移除特徵 vs 換正規化」的對決答案：**兩者是替代品不疊加**（T002 9-cell：prefill 下
   drop_body15 多餘 Δ0.0001；兩路同撞 ~0.734–0.75 Shadow/Body 殘餘 floor，對並用免疫）。
3. **隔夜黏合佔多少**：drift 面小（時段階梯 open30 0.913 > mid 0.897，size-matched；
   body1 KL 三桶均勻 → 無 session-reset 立案）。MI 面 h1/h5 零效應（跨界 0.9%/4.5%）；
   **h60 重要**——跨界佔比 44%（稀疏標的 ≪270 bars/session），session-pure 標籤使晚折
   MI +70~78%（msr101 +0.0132→+0.0225），歸因乾淨在標籤協定（bar_within≈bar_all）。
   絕對量級仍 ~2% H(y)。
4. **穩定 101 集不需修訂**（現行 processor 下仍是 winner；train-internal 最優 cell 為
   prefill×msr101 0.7339/+0.0472，但對現任僅 −0.0046 AUC 邊際）。**條件性退役路徑**：
   若未來 processor 實作 flag-gated `fill_before_normalize`，拒絕清單變非必需
   （prefill×full 0.7464/+0.0464 零特徵犧牲等價）、stat 家族移除是唯一殘存 L2 增量（−0.012）。
5. **RL NoGo 不變**。三個發現皆不觸及經濟量級根因：h60 sess-MI +0.0225 仍 ~2% H(y) 且
   語意是 activity（sizing 素材）；signflip 全臂 0.00 概念穩。

## 冠軍（deliverable，非交易 alpha）

- **機制**：1min 主漂移 = fill-order artifact（stale-fill run 結構）；診斷 flag
  `data.diag_skip_tail_fill`（預設 False）。
- **Train-internal 最優 cell**：prefill×msr101（0.7339/+0.0472）；未 frozen 確認（test
  保護），現行部署預設仍為 cacheref×msr101（ff T004 已 frozen 確認）。
- **方法學協定**：tw 1min 監督 probe 在 h≥60 預設 per-session label（`--stage session`
  sess_pure 協定）；h≤5 不必。
- 工具：`l3_session_sweep.py`（NaN-preserving raw cache + 事後 L3 變換 + variant×set
  網格 + session 量測；raw cache 40 檔已建 `_v3_rawnf_hm.npz` 可重用）。

## 飽和軸

- L3 變換軸（zscore w / rank rw / tanh / soft clip）：prefill 之外全被支配，勿再掃
- L2×L3 並用軸：不疊加，殘餘 ~0.734–0.75 為不可達 floor（同日線 0.807 殘餘同類）
- session-reset 特徵處理：時段均勻性否證立案，勿投

## Open threads

- rank1350 一致的 h60 MI 增量（+0.007，activity 面）→ sizing/vol-targeting 軸素材
  （接 [[project_exposure_cost_axes_exhausted]] 重開脈絡）
- `fill_before_normalize` 的 processor 級 flag-gated 實作（若未來 1min 工作重啟才做；
  目前僅存在於診斷工具事後變換）
- prefill×msr101 的 frozen 確認（若未來需要部署級證據，須同 panel 對照三組合並明示
  test 第三次使用）

## baseline.md diff

§C-5 新增 **L-L3S01**；§C-6 campaign 索引新增 tw_1min_l3session 條目。
