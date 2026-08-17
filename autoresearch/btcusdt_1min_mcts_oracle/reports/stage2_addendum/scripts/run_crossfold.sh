#!/bin/zsh
# Q7 交叉測試：4 個真 best checkpoint × 4 folds（跳過已在 stage2_results.tsv 的本 fold 組合）
# 沿用 s2_arm_replay 同儀器；--hysteresis 0 略過遲滯欄；輸出獨立 TSV 不污染正式報表。
set -e
cd ~/Documents/RLHF_Quant
OUT=/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant/da693c95-5a87-4566-888c-361042045498/scratchpad/crossfold_results.tsv

typeset -A MODELS
MODELS[A1F3]="saved_models/s2_g1_a1_F3_s42/Training_1/BestTraining_1_total_assets_21099.230_timesteps_2211840"
MODELS[A1F4]="saved_models/s2_g1_a1_F4_s42/Training_1/BestTraining_1_total_assets_7592.607_timesteps_2129920"
MODELS[A0F3]="saved_models/s2_g1_a0_F3_s42/Training_1/BestTraining_1_total_assets_12346.445_timesteps_1556480"
MODELS[A0F4]="saved_models/s2_g1_a0_F4_s42/Training_1/BestTraining_1_total_assets_11120.199_timesteps_1966080"

for key in A1F3 A1F4 A0F3 A0F4; do
  own_fold=${key: -2}
  for fold in F1 F2 F3 F4; do
    if [[ $fold == $own_fold ]]; then continue; fi
    echo "=== $key -> $fold ($(date +%H:%M:%S)) ==="
    uv run python tools/mcts_oracle/s2_arm_replay.py \
      --fold $fold --label "XF_${key}_on_${fold}" \
      --model-path "${MODELS[$key]}" --hysteresis 0 --out "$OUT"
  done
done
echo "ALL DONE $(date +%H:%M:%S)"
