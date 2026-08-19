#!/bin/bash
# Stage 4 追加臂（用戶 2026-08-19）：不區分 fold —— 全 dev 資料單一訓練。
# 幾何 = wf_folds_15min.json F4（train → 2021-07-01、valid 2021-07-01→2022-01-01，
# 即「不做 walk-forward、最大訓練集」的極限形式；2022+ test 凍結不碰）。
# 目的：對照同 h 的 F3 臂，量 overfitting 斷崖是否 (1) 幅度收斂 (2) 起始 steps 後移。
# 嚴格 sequential：僅在 s4_run.sh 全部結束後執行。
# 執行（worktree root）：H=240 bash tools/mcts_oracle/s4_run_nofold.sh
set -u
PY="${PY:-~/Documents/RLHF_Quant/.venv/bin/python}"
H="${H:?請以 H=60|120|240 指定}"
FOLD="F4"
TED="2022-01-01"
RATE="0.8834945043"
AGREE="autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts/demo_agreement.py"
AGREE_OUT="autoresearch/btcusdt_1min_mcts_oracle/reports/stage4_agreement.tsv"

if pgrep -f "tools/mcts_oracle/s4_run.sh" > /dev/null; then
  echo "s4_run.sh 仍在執行——禁止並行訓練，中止。"
  exit 1
fi

demo="Datas/s4_demo_${FOLD}_h${H}.parquet"
if [ ! -f "$demo" ]; then
  echo "=== DEMO gen ${FOLD} h${H} $(date '+%F %T') ==="
  $PY tools/mcts_oracle/s2_make_demo.py --folds "$FOLD" --h-list "$H" || exit 1
fi

proj="s4_nofold_h${H}_s42"
echo "=== TRAIN ${proj} start $(date '+%F %T') ==="
$PY main.py --config configs/btcusdt_15min_s4.yaml \
  --data.train_end_date "$TED" \
  --data.train_valid_split_rate "$RATE" \
  --network.dqfd_demo_path "$demo" \
  --run.project_name "$proj" --run.seed 42
rc=$?
if [ $rc -ne 0 ]; then
  echo "=== TRAIN ${proj} FAILED rc=$rc $(date '+%F %T') ==="
  exit $rc
fi
echo "=== TRAIN ${proj} done $(date '+%F %T') ==="

best=$(find "saved_models/${proj}" -name 'Best*' -type f \
  | awk -F'total_assets_' '{split($2,a,"_"); print a[1], $0}' \
  | sort -g | tail -1 | cut -d' ' -f2-)
final=$(find "saved_models/${proj}" -name 'Final*' -type f | sort | tail -1)

if [ -n "$best" ]; then
  $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
    --label "nofold_h${H}_best" --model-path "$best"
fi
if [ -n "$final" ]; then
  $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
    --label "nofold_h${H}_final" --model-path "$final"
fi

# overfitting 雙軌曲線：全週期 ckpt 於 train 段與 valid 段各重放一次（argmax）
for ck in $(ls "saved_models/${proj}/checkpoints/"rl_model_*_steps.zip 2>/dev/null \
            | sed 's/.*rl_model_//; s/_steps.zip//' | sort -g); do
  mp="saved_models/${proj}/checkpoints/rl_model_${ck}_steps.zip"
  $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
    --label "nofold_h${H}_ck${ck}" --model-path "$mp" --taus
  $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
    --label "nofold_h${H}_ck${ck}" --model-path "$mp" --segment train --taus
done
[ -n "$best" ] && $PY tools/mcts_oracle/s4_arm_replay.py --fold "$FOLD" \
  --label "nofold_h${H}_best" --model-path "$best" --segment train --taus

mid="saved_models/${proj}/checkpoints/rl_model_819200_steps.zip"
tail_ck="saved_models/${proj}/checkpoints/rl_model_1474560_steps.zip"
models=""
[ -f "$mid" ] && models="nofold_h${H}_mid=${mid}"
[ -f "$tail_ck" ] && models="$models nofold_h${H}_tail=${tail_ck}"
[ -n "$final" ] && models="$models nofold_h${H}_final=${final}"
if [ -n "$models" ]; then
  $PY "$AGREE" --config configs/btcusdt_15min_s4.yaml --fold "$FOLD" \
    --demo "$demo" --n-bars 2700 --models $models --out "$AGREE_OUT"
fi
echo "=== NOFOLD h${H} ALL DONE $(date '+%F %T') ==="
