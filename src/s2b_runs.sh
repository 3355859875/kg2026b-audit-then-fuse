#!/usr/bin/env bash
# S2b：LLM 构建的知识先验接回柔性嵌入模型（本机 CPU）。超参沿用 S2a 主结果，不再调。
# 全量（10 轮，tag s2b_main）和 10% 训练数据（100 轮，tag s2b_low/f0.1）。3 路并行，可重入（已有种子跳过）。
# 知识库消融链：9B 第一轮（llm_*）→ + 核验轮（-verified）→ + 方向约束（-verified-guarded，S2b 的最终知识库）。
# 种子表先验的 soft / hard / noent 直接链接 S2a 的结果（同一代码、同一配置、同一种子），不重跑。
set -u
UV=$HOME/.local/bin/uv; L=../logs; R=../results
for D in NACC ADNI; do
  for pair in "s2b_main s2a_main" "s2b_low/f0.1 s2a_low/f0.1"; do
    set -- $pair
    mkdir -p $R/$1/$D
    for V in soft_l1_plr0.03_miss hard_miss noent_miss soft_noprior_plr0.03_miss; do
      [ -e $R/$1/$D/$V ] || ln -s "$(cd $R/$2/$D/$V && pwd)" $R/$1/$D/$V
    done
  done
done
S="soft --lam 1 --prior-lr 3e-2 --miss"
jobs=()
for D in NACC ADNI; do
  for F in "1.0 10 s2b_main" "0.1 100 s2b_low/f0.1"; do
    set -- $F
    C="--train-frac $1 --epochs $2 --log-every $2 --tag $3"
    G=Qwen3.5-9B-verified-guarded
    for A in "$S --prior llm_full_$G" "$S --prior llm_rule_$G" "$S --prior llm_compact_$G" "hard --miss --prior llm_full_$G" \
             "$S --prior llm_full_$G --ent-emb $G" "$S --ent-emb $G" \
             "$S --prior llm_full" "$S --prior llm_rule" "hard --miss --prior llm_full" "$S --prior llm_full_Qwen3.5-9B-verified" \
             "$S --prior llm_full_Qwen3.5-4B" "$S --prior llm_full_Qwen3.5-2B"; do
      jobs+=("$D --act $A $C")
    done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -S 4096 -I{} bash -c "TORCH_THREADS=3 $UV run python train_soft.py {} >> $L/s2b_runs.log 2>&1"
echo "QUEUE_DONE s2b" >> $L/s2b_runs.log
