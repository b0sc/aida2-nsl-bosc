#!/bin/zsh
# 18 Dec (Linux session): seed 5 of the no-pose T2 recipes (X14 ensemble growth), 2 jobs only to keep the laptop usable
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_NOPOSE=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
run NPC2_s5 NSL_SEED_OFF=5 ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
run NPNS_s5 NSL_SEED_OFF=5 ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
wait; echo "$(date "+%m-%d %H:%M:%S") NP s5 DONE" >> runs/mac_queue.log
