#!/bin/zsh
# 19 Dec (Linux) approach 3: best T2 recipe (CosFace, no-pose, yaw-aug 40, ISLR init) retrained WITHOUT minority signers (NSL_DROPSIG=1), seeds 22,23
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 NSL_NOPOSE=1 NSL_YAWAUG=40 NSL_DROPSIG=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for s in 22 23; do
run DROPSIG_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --cos --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
done
wait; echo "$(date "+%m-%d %H:%M:%S") DROPSIG s22,s23 DONE" >> runs/mac_queue.log
