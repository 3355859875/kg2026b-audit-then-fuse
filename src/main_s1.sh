#!/usr/bin/env bash
# S1 主结果：按验证集选出的配置（lr 3e-4、只加距离偏置、10 轮；NACC 与 ADNI 相同），10 个种子，path / random / none。
set -u
UV=$HOME/.local/bin/uv; L=../logs
for D in ADNI NACC; do
  TORCH_THREADS=2 $UV run python train_vkg.py "$D" --tag s1_main_A --variants path random none \
    --epochs 10 --log-every 5 --lr 3e-4 --mask-hops 0 > $L/main_A_$D.log 2>&1
done
echo "QUEUE_DONE main_A" >> $L/main_A_NACC.log
