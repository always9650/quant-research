#!/bin/bash
# Stage 4 Phase 2（§F 押錯側觸發 + 用戶 nofold 裁決，2026-08-19）：
#   1. F3 h240 s42 全週期 ckpt train 段補掃（overfitting 雙軌 F3 基線）
#   2. F4 h240 s42 = nofold 臂（s4_run_nofold.sh：demo 生成→訓練→雙軌→一致率）
#   3. F3 h240 seeds {123, 0} 複製（fold-win ≥2/3 seeds 判準，Stage 2 §9-7 沿用）
# 嚴格 sequential。執行（worktree root）：bash tools/mcts_oracle/s4_run_phase2.sh
set -u
PY="${PY:-~/Documents/RLHF_Quant/.venv/bin/python}"
FOLD="F3"
TED="2021-07-01"
RATE="0.8703814465"
AGREE="autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts/demo_agreement.py"
AGREE_OUT="autoresearch/btcusdt_1min_mcts_oracle/reports/stage4_agreement.tsv"

if pgrep -f "tools/mcts_oracle/s4_run.sh" > /dev/null; then
  echo "s4_run.sh 仍在執行——禁止並行，中止。"
  exit 1
fi

echo "=== PHASE2-1 F3 h240 s42 train-seg ckpt sweep start $(date '+%F %T') ==="
for ck in $(ls "saved_models/s4_bc_F3_h240_s42/checkpoints/"rl_model_*_steps.zip 2>/dev/null \
            | sed 's/.*rl_model_//; s/_steps.zip//' | sort -g); do
  $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
    --label "h240_ck${ck}" \
    --model-path "saved_models/s4_bc_F3_h240_s42/checkpoints/rl_model_${ck}_steps.zip" \
    --segment train --taus
done
echo "=== PHASE2-1 done $(date '+%F %T') ==="

echo "=== PHASE2-2 nofold (F4 geometry) h240 start $(date '+%F %T') ==="
H=240 bash tools/mcts_oracle/s4_run_nofold.sh
rc=$?
if [ $rc -ne 0 ]; then
  echo "=== PHASE2-2 FAILED rc=$rc ==="
  exit $rc
fi

run_seed() {
  seed="$1"
  proj="s4_bc_${FOLD}_h240_s${seed}"
  demo="Datas/s4_demo_${FOLD}_h240.parquet"
  echo "=== TRAIN ${proj} start $(date '+%F %T') ==="
  $PY main.py --config configs/btcusdt_15min_s4.yaml \
    --data.train_end_date "$TED" \
    --data.train_valid_split_rate "$RATE" \
    --network.dqfd_demo_path "$demo" \
    --run.project_name "$proj" --run.seed "$seed"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== TRAIN ${proj} FAILED rc=$rc $(date '+%F %T') ==="
    return $rc
  fi
  echo "=== TRAIN ${proj} done $(date '+%F %T') ==="

  best=$(find "saved_models/${proj}" -name 'Best*' -type f \
    | awk -F'total_assets_' '{split($2,a,"_"); print a[1], $0}' \
    | sort -g | tail -1 | cut -d' ' -f2-)
  final=$(find "saved_models/${proj}" -name 'Final*' -type f | sort | tail -1)
  if [ -n "$best" ]; then
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h240_s${seed}_best" --model-path "$best"
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h240_s${seed}_best" --model-path "$best" --segment train --taus
  fi
  if [ -n "$final" ]; then
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h240_s${seed}_final" --model-path "$final"
  fi
  for ck in $(ls "saved_models/${proj}/checkpoints/"rl_model_*_steps.zip 2>/dev/null \
              | sed 's/.*rl_model_//; s/_steps.zip//' | sort -g); do
    $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
      --label "h240_s${seed}_ck${ck}" \
      --model-path "saved_models/${proj}/checkpoints/rl_model_${ck}_steps.zip" --taus
  done
  $PY autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts/split_selection.py \
    --fold "$FOLD" --run-dir "saved_models/${proj}" \
    --out autoresearch/btcusdt_1min_mcts_oracle/reports/stage4_split_selection.tsv || true
  [ -n "$final" ] && $PY "$AGREE" --config configs/btcusdt_15min_s4.yaml --fold "$FOLD" \
    --demo "$demo" --n-bars 2700 --models "h240_s${seed}_final=${final}" --out "$AGREE_OUT"
  echo "=== SEED ${seed} ALL DONE $(date '+%F %T') ==="
}

run_seed 123
run_seed 0
echo "=== S4 PHASE2 ALL DONE $(date '+%F %T') ==="
