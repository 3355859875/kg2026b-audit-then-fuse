#!/usr/bin/env bash
# S3 横向对比统计：表格基线（ep0）与本项目模型（链接到 S2a / S2b 结果）同表，对 DemRKGL 与对 soft 做病人级配对。
set -u
UV=$HOME/.local/bin/uv; R=../results
S=soft_l1_plr0.03_miss; G=${S}_P-llm_full_Qwen3.5-9B-verified-guarded
for D in NACC ADNI; do
  for pair in "s3_base s2a_main s2b_main" "s3_base_low/f0.1 s2a_low/f0.1 s2b_low/f0.1"; do
    set -- $pair
    for V in $S noent_miss hard_miss soft_noprior_plr0.03_miss; do
      [ -e $R/$1/$D/$V ] || ln -s "$(cd $R/$2/$D/$V && pwd)" $R/$1/$D/$V
    done
    [ -e $R/$1/$D/$G ] || ln -s "$(cd $R/$3/$D/$G && pwd)" $R/$1/$D/$G
  done
done
B="lr@0 rf@0 xgb@0 lgbm@0 lr_miss@0 rf_miss@0 xgb_miss@0 lgbm_miss@0"
for F in "s3_base 10" "s3_base_low/f0.1 100"; do
  set -- $F
  N="$S@$2 noent_miss@$2 hard_miss@$2 soft_noprior_plr0.03_miss@$2 $G@$2"
  P=""
  for b in $B; do P="$P $b:demrkg $S@$2:$b"; done
  P="$P $S@$2:demrkg $G@$2:demrkg noent_miss@$2:demrkg"
  $UV run python analyze_s1.py --tag $1 --epoch 0 --variants $B $N --pairs $P > ../logs/analyze_${1//\//_}.log 2>&1 &
done
wait
