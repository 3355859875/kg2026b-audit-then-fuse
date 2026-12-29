#!/usr/bin/env bash
# 等 NACC 调参两路队列都结束，再跑 NACC 的两个探针（图先验初始化 L2、1 跳屏蔽 L3），两路并行。只看验证集。
set -u
L=../logs; UV=$HOME/.local/bin/uv
until [ "$(grep -h QUEUE_DONE $L/tune_NACC_*.log 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done
COMMON="--seeds 51 37 67 --epochs 60 --eval-epochs 5 10 20 30 45 --log-every 10 --lr 3e-4"
TORCH_THREADS=4 $UV run python train_vkg.py NACC --tag s1_probe/init_L2 --variants path random $COMMON --bias-init 0,2,1,0,-1,-2 > $L/probe_NACC_init_L2.log 2>&1 &
TORCH_THREADS=4 $UV run python train_vkg.py NACC --tag s1_probe/mh1_L3 --variants path random $COMMON --mask-hops 1 --layers 3 > $L/probe_NACC_mh1_L3.log 2>&1 &
wait
echo "QUEUE_DONE probe NACC" >> $L/probe_NACC_init_L2.log
