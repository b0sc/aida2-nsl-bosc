#!/bin/zsh
# 19 Dec (Linux session): CV (3 folds) of the no-pose C2 recipe with simulated shoulder shift + repair (NSL_SHCV) and multi-view dumps (NSL_MV=4). Starts after runs/mac_nce.sh.
cd ~/aida-nsl/final
until grep -q "NCE C2 s0,s1 DONE" runs/mac_queue.log; do sleep 60; done
d=runs/cv_SHCV_s0; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
env NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/$d PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 NSL_SHIFT3=1 NSL_NOPOSE=1 NSL_SHCV=1 NSL_MV=4 \
  ../.venv/bin/python -u nsl.py cv --epochs 200 --folds 3 --strong-aug --shift-eval --dump --seed 0 --shift-aug --init $HOME/aida-nsl/v10/work_C2/islr_xs.pt > $d/log.txt 2>&1
echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log
