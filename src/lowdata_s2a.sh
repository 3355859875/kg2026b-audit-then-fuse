#!/usr/bin/env bash
# S2a 少量数据实验（待确认后再跑）：训练集只用 10% / 25% / 50%（分层抽样，子集由种子决定，各方案相同），
# 验证 / 测试集不变。超参沿用主结果、不再调；轮数按“梯度步数与全量 10 轮相同”换算：100 / 40 / 20 轮。3 路并行，可重入。
set -u
UV=$HOME/.local/bin/uv; L=../logs
jobs=()
for D in ADNI NACC; do
  for F in "0.1 100" "0.25 40" "0.5 20"; do
    set -- $F
    for A in "hard --miss" "soft --lam 1 --prior-lr 3e-2 --miss" "soft_noprior --prior-lr 3e-2 --miss" "noent --miss"; do
      jobs+=("$D --act $A --train-frac $1 --epochs $2 --log-every $2 --tag s2a_low/f$1")
    done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} >> $L/lowdata_s2a.log 2>&1"
echo "QUEUE_DONE s2a_low" >> $L/lowdata_s2a.log
