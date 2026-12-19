#!/bin/zsh
# 19 Dec (Linux session): hedge = 2 full no-pose C2 T2 models with the contrastive loss (NSL_NCE=1), started after runs/mac_ct.sh.
cd ~/aida-nsl/final
until grep -q "CONF/TCN T1 s0,s1 DONE" runs/mac_queue.log; do sleep 60; done
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 NSL_NOPOSE=1 NSL_NCE=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for s in 0 1; do
run NCEC2_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --tau 1 --gamma 1 --t2-mode knn --init $I --out sub.csv &
done
wait; echo "$(date "+%m-%d %H:%M:%S") NCE C2 s0,s1 DONE" >> runs/mac_queue.log
