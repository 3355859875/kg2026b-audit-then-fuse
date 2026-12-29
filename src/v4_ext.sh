#!/usr/bin/env bash
# V4-D 服务器队列：外部队列；每项单独一个进程
cd "$(dirname "$0")" && mkdir -p out && rm -f out/DONE out/FAILED; export BASE_THREADS=6 OMP_NUM_THREADS=6
for m in lgbm xgb rf; do for j in "ADNI full" "AIBL full" "ADNI drop" "AIBL drop" "ADNIold old" "AIBLold old"; do echo "$j $m"; done; done |
  xargs -P 5 -L 1 "$HOME/.venv/bin/python" -W ignore v3_server.py && touch out/DONE || touch out/FAILED
