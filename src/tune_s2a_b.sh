#!/usr/bin/env bash
# S2a 第二轮：知识参数单独学习率、缺失标记、去掉 MRI 随机投影。只看验证集，3 个种子、30 轮，3 路并行，可重入。
set -u
UV=$HOME/.local/bin/uv; L=../logs
COMMON="--tag s2a_tune --seeds 51 37 67 --epochs 30 --eval-epochs 5 10 15 20 --log-every 5"
jobs=()
for D in ADNI NACC; do
  for A in "soft --lam 0 --prior-lr 3e-3" "soft --lam 0 --prior-lr 3e-2" "soft --lam 1 --prior-lr 3e-2" "soft --lam 10 --prior-lr 3e-2" \
           "soft_noprior --prior-lr 3e-2" "hard --miss" "noent --miss" "soft --lam 1 --miss" "hard --mri none" "noent --mri none"; do
    jobs+=("$D --act $A")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} $COMMON >> $L/tune_s2a_b.log 2>&1"
echo "QUEUE_DONE s2a_tune_b" >> $L/tune_s2a_b.log
