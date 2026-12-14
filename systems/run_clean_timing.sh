#!/bin/bash
# Clean timings for the paper's cost section, one run at a time on an IDLE machine (start from systems/):
#   caffeinate -i nohup bash ./run_clean_timing.sh > clean_timing_stdout.log 2>&1 &
# 1. Lorenz-63 (~15 min, 3 repeats): Algorithm 3 fixed / trace trigger, MC, nominal curves
# 2. KS (~2 h): 80-step segments, a long-window segment, MC, nominal-curve segments and the full short-window nominal curves
# Results: systems/timing/clean_timing.csv (one row per case, appended)
cd "$(dirname "$0")"
PY="$(cd .. && pwd)/venv/bin/python"
echo "start $(date)"
(cd lorenz63 && "$PY" -u run_clean_timing.py) > clean_timing_l63.log 2>&1
echo "lorenz63 done $(date)"
(cd ks && "$PY" -u run_clean_timing.py) > clean_timing_ks.log 2>&1
echo "all done $(date)"
"$PY" timing_summary.py > clean_timing_summary.txt 2>&1
