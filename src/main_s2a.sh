#!/usr/bin/env bash
# S2a 主结果：按验证集选定的配置（缺失标记、MRI 随机投影、lr 3e-4、10 轮），10 个种子；另加两项消融（无缺失标记、MRI CNN）。3 路并行，可重入。
set -u
UV=$HOME/.local/bin/uv; L=../logs
COMMON="--tag s2a_main --epochs 10 --log-every 5"
jobs=()
for D in ADNI NACC; do
  for A in "pub --miss" "hard --miss" "soft --lam 1 --prior-lr 3e-2 --miss" "soft_noprior --prior-lr 3e-2 --miss" "noent --miss" \
           "pub" "pub --miss --mri cnn"; do
    jobs+=("$D --act $A")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} $COMMON >> $L/main_s2a.log 2>&1"
echo "QUEUE_DONE s2a_main" >> $L/main_s2a.log
