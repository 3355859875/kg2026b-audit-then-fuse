#!/usr/bin/env bash
# S2b 配对统计（判定见作业 README「S2b 记录」）。全量第 10 轮、10% 数据第 100 轮。
set -u
UV=$HOME/.local/bin/uv
S=soft_l1_plr0.03_miss; G=Qwen3.5-9B-verified-guarded; F=${S}_P-llm_full_$G
V="$S $F ${S}_P-llm_rule_$G ${S}_P-llm_compact_$G hard_miss_P-llm_full_$G ${F}_etext ${S}_etext ${S}_P-llm_full ${S}_P-llm_rule
   hard_miss_P-llm_full ${S}_P-llm_full_Qwen3.5-9B-verified ${S}_P-llm_full_Qwen3.5-4B ${S}_P-llm_full_Qwen3.5-2B hard_miss noent_miss
   soft_noprior_plr0.03_miss"
P="$F:$S ${S}_P-llm_rule_$G:$S $F:noent_miss ${S}_P-llm_compact_$G:$F ${F}_etext:$F ${S}_etext:$S
   ${S}_P-llm_full_Qwen3.5-9B-verified:${S}_P-llm_full $F:${S}_P-llm_full_Qwen3.5-9B-verified
   ${S}_P-llm_full_Qwen3.5-4B:${S}_P-llm_full ${S}_P-llm_full_Qwen3.5-2B:${S}_P-llm_full
   $F:hard_miss_P-llm_full_$G hard_miss_P-llm_full_$G:hard_miss $F:demrkg $F:soft_noprior_plr0.03_miss"
$UV run python analyze_s1.py --tag s2b_main --epoch 10 --variants $V --pairs $P > ../logs/analyze_s2b_main.log 2>&1 &
$UV run python analyze_s1.py --tag s2b_low/f0.1 --epoch 100 --variants $V --pairs $P > ../logs/analyze_s2b_low.log 2>&1 &
wait
