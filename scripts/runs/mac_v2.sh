#!/bin/zsh
# 17 Dec: shift-eval v2 (measured camera change) for X3's model types + trimmed, and the new camera-aug model (CAMAUG)
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_SHIFT2=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
cvrun() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log; }
CV=(../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --shift-eval --dump --seed 0 --init $I)
cvrun v2_C2_s0 $CV --shift-aug &
cvrun v2_C2ns_s0 $CV &
cvrun v2_C2trim_s0 NSL_TRIM=1 $CV --shift-aug &
cvrun v2_CAM_s0 NSL_CAMAUG=1 $CV --shift-aug &
wait
echo "$(date '+%m-%d %H:%M:%S') V2 DONE" >> runs/mac_queue.log
