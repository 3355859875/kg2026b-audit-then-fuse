#!/usr/bin/env bash
# S1 第二轮探针：让图结构真正起作用（图先验初始化偏置、偏置不衰减、3 层、1 跳屏蔽）。只看验证集。
# 用法：bash probe_s1.sh <数据集>
set -u
D=$1; UV=$HOME/.local/bin/uv
COMMON="--seeds 51 37 67 --epochs 60 --eval-epochs 5 10 20 30 45 --log-every 10 --lr 3e-4"
TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag s1_probe/init_L2 --variants path random $COMMON --bias-init 0,2,1,0,-1,-2
TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag s1_probe/init_L3 --variants path random $COMMON --bias-init 0,2,1,0,-1,-2 --layers 3
TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag s1_probe/none_L3 --variants none $COMMON --layers 3
TORCH_THREADS=3 $UV run python train_vkg.py "$D" --tag s1_probe/mh1_L3 --variants path random $COMMON --mask-hops 1 --layers 3
echo "QUEUE_DONE probe $D"
