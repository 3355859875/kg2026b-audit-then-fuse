# V6 冻结后的一次性外部评估：每个组合一个独立进程，只存概率
cd ~/kg_v6; export BASE_THREADS=1 OMP_NUM_THREADS=1; mkdir -p final; ln -sfn ~/kg_v6/in final/in; mkdir -p final/out; cp v3_models.py v5_core.py v5_run.py v6_core.py v6_run.py v6_few.py final/; cd final
{ for t in rADNI ADNI rAIBL AIBL; do for r in 0 5 10 15; do echo "v6_few.py $t 3 3 $r $((r+5))"; done; done
  for t in rADNI ADNI; do for k in 3 30; do for n in 0 10; do for c in 0 1 2 3 4 5 6 7 8 9 10 11; do echo "v6_run.py $t $k $c $((c+1)) 3 $n $c"; done; done; done; done
  for t in rAIBL AIBL; do for c in 0 1; do echo "v6_run.py $t 3 $c $((c+1)) 3 0 0"; for r in 0 1 2 3 4 5; do echo "v6_run.py $t 3 $c $((c+1)) 3 10 $r"; done; done; done; } | nice -n 5 xargs -P 20 -L 1 ~/.venv/bin/python -W ignore > ../logs/final.log 2>&1
echo done > ../logs/finished_final
