# Handoff prompt — PPO action-advantage readiness 實驗

你在 `~/Documents/RLHF_Quant__worktrees/ppo-action-advantage` 工作。請執行 `autoresearch/btcusdt_1min_ppo_actionadv/design.md` 的 Phase 0；目前設計仍是 DRAFT，先完成 read-only audit 與 smoke，**不得直接訓練 PPO**。HGB 重審的工作中產物尚未版控，僅可唯讀參考 `~/Documents/RLHF_Quant/autoresearch/btcusdt_1min_hgb_reval/report.md`；不可在原 worktree 修改或搬移它。

目標：驗證現有 BTCUSDT 1min observation 是否能同時學到：(a) 成本後的方向 action advantage；(b) 在既有方向資訊之上，inventory + volatility/regime 是否能讓「換倉或 abstain」更好。HGB 只是固定、小型的 action-value probe，不是最佳化的最終模型。

硬約束：

1. action 必是 target position `{-1,0,+1}`，依前一部位計算合法 transition 與成本；不可再用獨立買臂／賣臂，也不可在 prediction 後修正 invalid action。
2. observation 僅用 t 時刻前資料，並 assert `current_position`、unrealized PnL、entry price、holding duration 均存在。
3. 禁止讀取或產生任何 2022-01-01 至 2025-05-02 frozen-test 新結果；該段已二次消費。只可使用 2017-08 至 2021-12 DEV 做 Phase 0，且 outer windows 在報告中必稱 DEV-heldout。
4. 不得 over/under-sample 來宣稱資訊提升。可做帶權重訓練，但所有經濟讀數必回到原始完整時間軸；MI 使用 natural/balanced 雙報和 matched shift null（L-IMB01）。
5. raw softmax confidence 不可當交易信心；使用 action-value margin 與 temporal uncertainty / LCB。top-n 必是只依過去 score 分布的容量規則。
6. oracle / hindsight best action 只能作上界與 vol-matched / block-shift null 校正，不可放入 observation、label 或訓練資料。
7. 先用 `--smoke` 確認 target、成本、purge、資料索引、null。任何 smoke 失敗即停止；不要以近似值繼續跑。
8. 沿用既有凍結工具鏈的 data loading、fold geometry 和 maker-chain accounting literal；新成本常數或 reference policy 必須在實作前寫入 design，不能暗中猜定。
9. 先盤點 2025-05-02 後是否有完全未讀取資料；沒有新鮮 test 時，最後結論只能是 readiness，不可說 OOS 或可交易。
10. 按 commit 分層：design freeze → code+smoke → DEV results → report/closure。不要改現有 shared modules，優先新增 `tools/feature_diagnostics/actionadv_probe.py`。

交付物：

- 補全並 FROZEN 的 design（需清楚定義 fixed-horizon target、reference continuation、成本、decision cadence、容量規則與 gate）；
- `actionadv_probe.py` 的 smoke + zero-fit target audit；
- `results_actionadv.tsv` / event 明細 / report（只有 gate 通過才進 HGB probe）；
- 報告必比較 D（方向）、S（state）、D+S、inventory-only、shift/vol-matched null；主比較是成本後 utility、Q1、mean、coverage、turnover，非 accuracy；
- 結案時明確判定 H-D / H-S 是否成立，以及是否值得另開 PPO env campaign。
