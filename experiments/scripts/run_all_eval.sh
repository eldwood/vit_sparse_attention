#!/bin/bash
# 在服务器上一次性跑完所有评估（建议 nohup 或 screen 后台运行）
# 用法: cd /root/transformer && bash experiments/scripts/run_all_eval.sh

DATA=/root/autodl-tmp/imagenet
LOG=results/experiment_log.csv

mkdir -p results

echo "========== 1. Baseline（全注意力）=========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --model vit_base_patch16_224 \
  --selector none --pruner none \
  --log-file "$LOG" \
  --note "baseline"

echo "========== 2. Quest + Top-p, budget=160 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 160 \
  --pruner top_p --threshold 0.9 \
  --log-file "$LOG" \
  --note "quest_160_top_p_0.9"

echo "========== 3. Quest + Top-p, budget=128 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 128 \
  --pruner top_p --threshold 0.9 \
  --log-file "$LOG" \
  --note "quest_128_top_p_0.9"

echo "========== 4. Quest + Top-p, budget=96 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 96 \
  --pruner top_p --threshold 0.9 \
  --log-file "$LOG" \
  --note "quest_96_top_p_0.9"

echo "========== 5. Quest + Top-p, budget=64 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 64 \
  --pruner top_p --threshold 0.9 \
  --log-file "$LOG" \
  --note "quest_64_top_p_0.9"

echo "========== 6. Quest + Top-p, budget=32 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 32 \
  --pruner top_p --threshold 0.9 \
  --log-file "$LOG" \
  --note "quest_32_top_p_0.9"

echo "========== 7. Quest + Top-p + Quantized Estimator (8-bit) =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 128 \
  --pruner top_p --threshold 0.9 \
  --estimator quantized --quant-bits 8 \
  --log-file "$LOG" \
  --note "quest_128_top_p_quant8"

echo "========== 8. Quest only（无 Pruner）budget=64 =========="
python experiments/eval_imagenet.py \
  --data "$DATA" \
  --selector quest --budget 64 \
  --pruner none \
  --log-file "$LOG" \
  --note "quest_64_no_pruner"

echo "========== 全部完成 =========="
echo "查看结果: cat $LOG"
echo "Markdown 表: cat results/experiment_log.md"
