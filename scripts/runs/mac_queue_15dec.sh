#!/bin/zsh
# 15 Dec night queue, 3 jobs at a time. C2 = convtf initialised from ASL-pretrained weights (T2 use only).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
run(){ d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py "$@" > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log; }
FULL=(full --epochs 200 --seeds 3 --strong-aug --tau 1 --gamma 1 --t2-mode knn --init $I)
CV=(cv --epochs 200 --strong-aug --shift-eval --dump --seed 0)
( run C2_full $FULL --shift-aug --out sub_C2.csv; run C2ns_full $FULL --out sub_C2ns.csv ) &
( run cv_C2_s0 $CV --shift-aug --init $I ) &
( run cv_A_s0 $CV --angles --shift-aug; run cv_C2ns_s0 $CV --init $I ) &
wait
echo "$(date '+%m-%d %H:%M:%S') QUEUE DONE" >> runs/mac_queue.log
