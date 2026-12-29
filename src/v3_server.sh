#!/usr/bin/env bash
# S5 服务器后台队列：18 项（2 方向 × 3 组特征 × 3 种树模型），6 项并行；全部成功才写 out/DONE
cd "$(dirname "$0")" && mkdir -p out && rm -f out/DONE out/FAILED
export BASE_THREADS=6 OMP_NUM_THREADS=6
for m in lgbm xgb rf; do for f in drop ent full; do for d in o2n n2o; do echo "$d $f $m"; done; done; done |
  xargs -P 6 -L 1 "$HOME/.venv/bin/python" -W ignore v3_server.py && touch out/DONE || touch out/FAILED
