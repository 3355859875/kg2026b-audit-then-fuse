#!/usr/bin/env bash
# S1 调参队列：只看验证集。用法：bash tune_s1.sh <数据集> <lr>
# 每个配置 3 个种子，训练 60 轮，在 5/10/20/30/45/60 轮存验证预测；可重入（已完成的种子跳过）。
set -u
D=$1; LR=$2
UV=$HOME/.local/bin/uv
for MH in 0 2; do
  TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag "s1_tune/lr${LR}_mh${MH}" --variants path random \
    --seeds 51 37 67 --epochs 60 --eval-epochs 5 10 20 30 45 --log-every 10 --lr "$LR" --mask-hops "$MH"
done
TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag "s1_tune/lr${LR}_none" --variants none \
  --seeds 51 37 67 --epochs 60 --eval-epochs 5 10 20 30 45 --log-every 10 --lr "$LR"
echo "QUEUE_DONE $D $LR"
