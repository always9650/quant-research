# Closure — btcusdt_1min / realtime_dataprocessor_v2_fix_data

**Status**: Closed（結構性失敗 — L-D05~D11，Trial 002 已鎖入 yaml 為 standing baseline）
**期間**: 2026-05-07 ~ 2026-05-10（baseline.md §D #5）

## 知識去向
clean valid 重訓確認 V2+50×+Sortino 在 trading-real 仍失敗（Win Rate < 0.5），但 Trial 002 配置已鎖入 `configs/btcusdt_1min.yaml`（commit `7c599d6`）為新 standing baseline。
保留 `data_results.tsv` + `Research_Tree.md` + `reports/` 作審計；`summary.md` + `final_report.md` 搬 [_archive/](./_archive/)。

## baseline 對應
- §A 整體：standing baseline = fix_data Trial 002（V2 cache + Network3 PPO/Network + Sortino feedback）
- §A-3：feedback_type / sortino_weight / drawdown_weight 來源
- §A-4：processor_version=v2 採納
- §A-5：seed [42,123,0] 多 seed 必要性
- §C-1：L-D06/D09/D10(已撤)/D11 / §C-2：L-D07 / §C-4：L-D05/D08
- §D #5

升級時間：commit `66f290b`（2026-05-29）治理重構。
