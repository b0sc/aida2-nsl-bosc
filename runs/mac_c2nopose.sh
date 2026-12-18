#!/bin/zsh
# 18 Dec: no-pose replacements for X3's T2 models (C2 = shift-aug, C2ns = no shift-aug), ASL init, 3 seeds each
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NSL_NOPOSE=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log; }
for s in 0 1 2; do
  run NPC2_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
  run NPNS_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
done; wait
echo "$(date '+%m-%d %H:%M:%S') NPC2 DONE" >> runs/mac_queue.log
