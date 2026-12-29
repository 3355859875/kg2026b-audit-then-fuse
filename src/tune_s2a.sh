#!/usr/bin/env bash
# S2a 第一轮调参（激活方式），只看验证集。3 个种子、30 轮、在 5/10/15/20 轮存验证预测；3 路并行；可重入。
set -u
UV=$HOME/.local/bin/uv; L=../logs
COMMON="--tag s2a_tune --seeds 51 37 67 --epochs 30 --eval-epochs 5 10 15 20 --log-every 5"
jobs=()
for D in ADNI NACC; do
  for A in "pub" "hard" "noent" "soft_noprior" "soft --lam 0" "soft --lam 0.1" "soft --lam 1" "soft --lam 10"; do
    jobs+=("$D --act $A")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} $COMMON >> $L/tune_s2a.log 2>&1"
echo "QUEUE_DONE s2a_tune" >> $L/tune_s2a.log
