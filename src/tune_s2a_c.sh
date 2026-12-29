#!/usr/bin/env bash
# S2a 第三轮：在缺失标记基础上比较 MRI 表示（随机投影 / CNN 交叉拟合 logit / 不用）。只看验证集，3 种子、30 轮，3 路并行，可重入。
set -u
UV=$HOME/.local/bin/uv; L=../logs
COMMON="--tag s2a_tune --seeds 51 37 67 --epochs 30 --eval-epochs 5 10 15 20 --log-every 5 --miss"
jobs=()
for D in ADNI NACC; do
  for A in "noent --mri cnn" "hard --mri cnn" "soft --lam 1 --mri cnn" "pub --mri cnn" "noent --mri none" "pub" "soft --lam 1 --prior-lr 3e-2 --mri cnn"; do
    jobs+=("$D --act $A")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} $COMMON >> $L/tune_s2a_c.log 2>&1"
echo "QUEUE_DONE s2a_tune_c" >> $L/tune_s2a_c.log
