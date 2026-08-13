#!/bin/bash
# Stage 2 G1 sequential runner（禁止並行訓練）：A1/F3 → A1/F4 → A0/F3 → A0/F4
# 每個 run：3M steps 訓練 → best/final checkpoint 各過一次 s2_arm_replay 裁決。
# 執行（worktree root）：bash tools/mcts_oracle/s2_run_g1.sh
set -u
PY="${PY:-~/Documents/RLHF_Quant/.venv/bin/python}"

rate_of() { case "$1" in F3) echo 0.8703814465 ;; F4) echo 0.8834945043 ;; F1) echo 0.8237140225 ;; F2) echo 0.8484757381 ;; esac; }
ted_of()  { case "$1" in F3) echo 2021-07-01 ;; F4) echo 2022-01-01 ;; F1) echo 2020-07-01 ;; F2) echo 2021-01-01 ;; esac; }

run_one() {
  arm="$1"; fold="$2"; label_arm="$3"
  proj="s2_g1_${arm}_${fold}_s42"
  demo_flags=""
  if [ "$arm" = "a1" ]; then
    demo_flags="--network.enable_dqfd_demo true --network.dqfd_demo_path Datas/s2_demo_${fold}.parquet"
  fi
  echo "=== TRAIN ${proj} start $(date '+%F %T') ==="
  $PY main.py --config configs/btcusdt_15min_s2.yaml \
    --data.train_end_date "$(ted_of "$fold")" \
    --data.train_valid_split_rate "$(rate_of "$fold")" \
    --feedback.pnl_shaping_sigma_path "Datas/s2_demo_${fold}.parquet" \
    $demo_flags \
    --run.project_name "$proj" --run.seed 42 --run.save_final_model true
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== TRAIN ${proj} FAILED rc=$rc $(date '+%F %T') ==="
    return $rc
  fi
  echo "=== TRAIN ${proj} done $(date '+%F %T') ==="

  # 以 total_assets 數值挑真 best（字典序會把 9xxx 排在 21xxx 後——G1 首輪實測踩雷，
  # F3/A0F3/A0F4 三個 run 均需 *_fix 補正列）
  best=$(find "saved_models/${proj}" -name 'Best*' -type f \
    | awk -F'total_assets_' '{split($2,a,"_"); print a[1], $0}' \
    | sort -g | tail -1 | cut -d' ' -f2-)
  if [ -n "$best" ]; then
    $PY tools/mcts_oracle/s2_arm_replay.py --fold "$fold" \
      --label "G1_${label_arm}_${fold}_s42_best" --model-path "$best"
  else
    echo "=== REPLAY ${proj}: no Best checkpoint found ==="
  fi
  final=$(find "saved_models/${proj}" -name 'Final*' -type f | sort | tail -1)
  if [ -n "$final" ]; then
    $PY tools/mcts_oracle/s2_arm_replay.py --fold "$fold" \
      --label "G1_${label_arm}_${fold}_s42_final" --model-path "$final"
  else
    echo "=== REPLAY ${proj}: no Final checkpoint found ==="
  fi
  echo "=== REPLAY ${proj} done $(date '+%F %T') ==="
}

run_one a1 F3 A1
run_one a1 F4 A1
run_one a0 F3 A0
run_one a0 F4 A0
echo "=== G1 ALL DONE $(date '+%F %T') ==="
