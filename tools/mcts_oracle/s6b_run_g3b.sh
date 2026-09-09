#!/bin/bash
# Stage 6b §10 G3b runner（well_cap1 Track I；禁止並行訓練）：單臂密度洞補格。
# 每臂：demo 物化 → 3M 訓練 → best/final 裁決（argmax + τ sweep）→ 全週期 ckpt
#       argmax 掃描（§9.4 相位比較讀數來源）→ best train 段重放（L-S2-04 (c)）
#       → demo 一致率三點。配方凍結沿 S5（btcusdt_1min_s5.yaml）。
# 相對 s6b_run_g3.sh 只改三件事：預設臂、輸出 TSV、demo 標籤來源（ext 標籤）。
# 訓練參數（config / λ_BC 排程 / 3M steps / ckpt 間距）逐字不動。
# 用法（worktree root）：bash tools/mcts_oracle/s6b_run_g3b.sh <ARM> <FOLD> <SEED>
#   ARM = ext 標籤欄名（如 demo_he_n8_c40）；預設 demo_he_n8_c40 F3 42
set -u
PY="${PY:-~/Documents/RLHF_Quant/.venv/bin/python}"
ARM="${1:-demo_he_n8_c40}"
FOLD="${2:-F3}"
SEED="${3:-42}"
DELTA=1
FOLDS_JSON="autoresearch/btcusdt_1min_mcts_oracle/wf_folds.json"
CFG="configs/btcusdt_1min_s5.yaml"
OUT_TSV="autoresearch/btcusdt_1min_mcts_oracle/reports/stage6b_g3b_results.tsv"
AGREE="autoresearch/btcusdt_1min_mcts_oracle/reports/stage2b_scripts/demo_agreement.py"
AGREE_OUT="autoresearch/btcusdt_1min_mcts_oracle/reports/stage6b_g3b_agreement.tsv"

TED=$($PY -c "import json;print(json.load(open('$FOLDS_JSON'))['folds']['$FOLD']['train_end_date'])")
RATE=$($PY -c "import json;print(json.load(open('$FOLDS_JSON'))['folds']['$FOLD']['train_valid_split_rate'])")

demo="Datas/s6b_demo_${FOLD}_${ARM}_d${DELTA}.parquet"
proj="s6b_g3b_${ARM//_/}_${FOLD}_s${SEED}"

echo "=== DEMO ${demo} $(date '+%F %T') ==="
LABELS="${LABELS:-Datas/s6b_labels_ext_${FOLD}_train_d${DELTA}.parquet}"
$PY tools/mcts_oracle/s6b_make_demo.py --arm "$ARM" --fold "$FOLD" --delta "$DELTA" \
  --labels-path "$LABELS" || exit 1

echo "=== TRAIN ${proj} start $(date '+%F %T') ==="
$PY main.py --config "$CFG" \
  --data.train_end_date "$TED" \
  --data.train_valid_split_rate "$RATE" \
  --network.dqfd_demo_path "$demo" \
  --network.dqfd_bc_use_weights true \
  --run.project_name "$proj" --run.seed "$SEED"
rc=$?
if [ $rc -ne 0 ]; then
  echo "=== TRAIN ${proj} FAILED rc=$rc $(date '+%F %T') ==="
  exit $rc
fi
echo "=== TRAIN ${proj} done $(date '+%F %T') ==="

# 真 best：total_assets 數值排序（L-S2-03 字典序陷阱）
best=$(find "saved_models/${proj}" -name 'Best*' -type f \
  | awk -F'total_assets_' '{split($2,a,"_"); print a[1], $0}' \
  | sort -g | tail -1 | cut -d' ' -f2-)
final=$(find "saved_models/${proj}" -name 'Final*' -type f | sort | tail -1)

if [ -n "$best" ]; then
  $PY tools/mcts_oracle/s4_arm_replay.py --config "$CFG" --fold "$FOLD" \
    --bar-min 1 --folds-json "$FOLDS_JSON" --out "$OUT_TSV" \
    --label "${ARM}_${FOLD}_s${SEED}_best" --model-path "$best" --taus
  $PY tools/mcts_oracle/s4_arm_replay.py --config "$CFG" --fold "$FOLD" \
    --bar-min 1 --folds-json "$FOLDS_JSON" --out "$OUT_TSV" \
    --label "${ARM}_${FOLD}_s${SEED}_best" --model-path "$best" --segment train --taus
else
  echo "=== REPLAY ${proj}: no Best checkpoint ==="
fi
if [ -n "$final" ]; then
  $PY tools/mcts_oracle/s4_arm_replay.py --config "$CFG" --fold "$FOLD" \
    --bar-min 1 --folds-json "$FOLDS_JSON" --out "$OUT_TSV" \
    --label "${ARM}_${FOLD}_s${SEED}_final" --model-path "$final" --taus
fi

# 全週期 ckpt argmax 掃描（鄰點穩定 L-S2-04 (b)；§9.4 相位分解讀數來源：
# ck ≤ 1,474,560 = 退火段、> 1.5M = 弱錨段）
for ck in $(ls "saved_models/${proj}/checkpoints/"rl_model_*_steps.zip 2>/dev/null \
            | sed 's/.*rl_model_//; s/_steps.zip//' | sort -g); do
  $PY tools/mcts_oracle/s4_arm_replay.py --config "$CFG" --fold "$FOLD" \
    --bar-min 1 --folds-json "$FOLDS_JSON" --out "$OUT_TSV" \
    --label "${ARM}_${FOLD}_s${SEED}_ck${ck}" \
    --model-path "saved_models/${proj}/checkpoints/rl_model_${ck}_steps.zip"
done

# demo 一致率三點：退火中(~0.82M)/退火尾(~1.47M)/終態(final)
mid="saved_models/${proj}/checkpoints/rl_model_819200_steps.zip"
tail_ck="saved_models/${proj}/checkpoints/rl_model_1474560_steps.zip"
models=""
[ -f "$mid" ] && models="$models ${ARM}_mid=$mid"
[ -f "$tail_ck" ] && models="$models ${ARM}_tail=$tail_ck"
[ -n "$final" ] && models="$models ${ARM}_final=$final"
if [ -n "$models" ]; then
  $PY "$AGREE" --config "$CFG" --fold "$FOLD" --folds-json "$FOLDS_JSON" \
    --demo "$demo" --n-bars 2700 --models $models --out "$AGREE_OUT"
fi
echo "=== ARM ${ARM} ${FOLD} s${SEED} DONE $(date '+%F %T') ==="
