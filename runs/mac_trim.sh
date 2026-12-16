#!/bin/zsh
# 16 Dec: ASL-initialised model with idle trimming, seeds 0-2 (compare with cv_C2_s0, gru-cv1 work2/work3)
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_TRIM=1
for s in 0 1 2; do ( d=runs/cv_C2trim_s$s; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --shift-aug --shift-eval --dump --seed $s --init $HOME/aida-nsl/v10/work_C2/islr_xs.pt > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log ) & done; wait
echo "$(date '+%m-%d %H:%M:%S') TRIM DONE" >> runs/mac_queue.log
