#!/bin/bash
# Stage 4 sequential runner（禁止並行訓練）：F3 h60 → h120 → h240。
# 每臂：3M 訓練 → best/final 裁決（argmax + τ{0.5,0.6,0.7}）→ 全週期 ckpt argmax 掃描
#       → best train 段重放（L-S2-04 (c)）→ demo 一致率三點（退火中/尾/終態）。
# 執行（worktree root）：bash tools/mcts_oracle/s4_run.sh
set -u
PY="${PY:-~/Documents/RLHF_Quant/.venv/bin/python}"
FOLD="F3"
TED="2021-07-01"
RATE="0.8703814465"
AGREE="autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts/demo_agreement.py"
AGREE_OUT="autoresearch/btcusdt_1min_mcts_oracle/reports/stage4_agreement.tsv"

run_arm() {
  h="$1"
  proj="s4_bc_${FOLD}_h${h}_s42"
  demo="Datas/s4_demo_${FOLD}_h${h}.parquet"
  echo "=== TRAIN ${proj} start $(date '+%F %T') ==="
  $PY main.py --config configs/btcusdt_15min_s4.yaml \
    --data.train_end_date "$TED" \
    --data.train_valid_split_rate "$RATE" \
    --network.dqfd_demo_path "$demo" \
    --run.project_name "$proj" --run.seed 42
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== TRAIN ${proj} FAILED rc=$rc $(date '+%F %T') ==="
    return $rc
  fi
  echo "=== TRAIN ${proj} done $(date '+%F %T') ==="

  # 真 best：total_assets 數值排序（L-S2-03 字典序陷阱）
  best=$(find "saved_models/${proj}" -name 'Best*' -type f \
    | awk -F'total_assets_' '{split($2,a,"_"); print a[1], $0}' \
    | sort -g | tail -1 | cut -d' ' -f2-)
  final=$(find "saved_models/${proj}" -name 'Final*' -type f | sort | tail -1)

  if [ -n "$best" ]; then
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h${h}_best" --model-path "$best"
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h${h}_best" --model-path "$best" --segment train --taus
  else
    echo "=== REPLAY ${proj}: no Best checkpoint ==="
  fi
  if [ -n "$final" ]; then
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h${h}_final" --model-path "$final"
  fi

  # 全週期 ckpt argmax 掃描（鄰點穩定 L-S2-04 (b)）
  for ck in $(ls "saved_models/${proj}/checkpoints/"rl_model_*_steps.zip 2>/dev/null \
              | sed 's/.*rl_model_//; s/_steps.zip//' | sort -g); do
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h${h}_ck${ck}" \
      --model-path "saved_models/${proj}/checkpoints/rl_model_${ck}_steps.zip" --taus
  done

  # demo 一致率三點：退火中(~0.82M)/退火尾(~1.47M)/終態(final)
  mid="saved_models/${proj}/checkpoints/rl_model_819200_steps.zip"
  tail_ck="saved_models/${proj}/checkpoints/rl_model_1474560_steps.zip"
  models=""
  [ -f "$mid" ] && models="h${h}_mid=${mid}"
  [ -f "$tail_ck" ] && models="$models h${h}_tail=${tail_ck}"
  [ -n "$final" ] && models="$models h${h}_final=${final}"
  if [ -n "$models" ]; then
    $PY "$AGREE" --config configs/btcusdt_15min_s4.yaml --fold "$FOLD" \
      --demo "$demo" --n-bars 2700 --models $models --out "$AGREE_OUT"
  fi
  echo "=== ARM h${h} ALL DONE $(date '+%F %T') ==="
}

run_arm 60
run_arm 120
run_arm 240
echo "=== S4 ALL DONE $(date '+%F %T') ==="
