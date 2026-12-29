# V6 开发作业（只用 NACC 两代病人）；用法 bash v6_dev.sh <node|few>
cd ~/kg_v6; export BASE_THREADS=1 OMP_NUM_THREADS=1
P="nice -n 5 xargs -P 13 -L 1 $HOME/.venv/bin/python -W ignore"
if [ $1 = few ]; then for d in o2n n2o; do for k in 3 30; do for r in 0 5; do echo $d $k 2 $r $((r+5)); done; done; done | $P v6_few.py > logs/few.log 2>&1
else rm -f out/node_*; for n in 0 10 20; do for d in n2o o2n; do for k in 3 30; do for c in 0 1 2 3 4 5 6 7 8 9 10 11; do echo $d $k $c $((c+1)) 2 $n $c; done; done; done; done | $P v6_run.py > logs/dev.log 2>&1; fi
echo done >> logs/finished_$1
