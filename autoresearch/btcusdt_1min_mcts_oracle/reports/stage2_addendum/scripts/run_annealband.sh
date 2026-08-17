#!/bin/zsh
# Q2 退火帶密集重放：3 run × 18 週期 checkpoints，argmax only，1min replay_1x 同儀器
set -e
cd ~/Documents/RLHF_Quant
OUT=/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant/da693c95-5a87-4566-888c-361042045498/scratchpad/annealband_results.tsv

for run fold in s2_g1_a1_F3_s42 F3 s2_g1_a1_F4_s42 F4 s2_g1_a0_F3_s42 F3; do
  for ckpt in saved_models/$run/checkpoints/rl_model_*_steps.zip; do
    steps=$(basename $ckpt | sed -E 's/rl_model_([0-9]+)_steps.zip/\1/')
    echo "=== $run @$steps ($(date +%H:%M:%S)) ==="
    uv run python tools/mcts_oracle/s2_arm_replay.py \
      --fold $fold --label "AB_${run#s2_g1_}_@${steps}" \
      --model-path "$ckpt" --hysteresis 0 --out "$OUT"
  done
done
echo "ALL DONE $(date +%H:%M:%S)"
