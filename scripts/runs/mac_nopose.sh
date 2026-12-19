#!/bin/zsh
# 17 Dec: CV (shift-eval v3) of a C2-style model that never sees pose nose/elbows/wrists
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_SHIFT3=1 NSL_NOPOSE=1
I=$HOME/aida-nsl/v10/work_C2/islr_xs.pt
d=runs/v3_NOPOSE_s0; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --shift-eval --dump --seed 0 --shift-aug --init $I > $d/log.txt 2>&1
echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log
