#!/bin/zsh
# 19 Dec (Linux): CosFace no-pose C2 T2 models WITH camera-yaw augmentation (NSL_YAWAUG=25), seeds 8,9
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 NSL_NOPOSE=1 NSL_YAWAUG=25
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for s in 8 9; do
run NPCOSYAW_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --cos --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
done
wait; echo "$(date "+%m-%d %H:%M:%S") NPCOSYAW s8,s9 DONE" >> runs/mac_queue.log
