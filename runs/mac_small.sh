#!/bin/zsh
# 19 Dec (Linux): small-model T2 CV on the Mac GPU: NSL_D 64 / 128 / 256 from scratch, 3 folds, no-pose, v3 corruption eval.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_NOPOSE=1 NSL_SHIFT3=1
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for D in 64 128 256; do
run cv_SMALL_d$D NSL_D=$D ../.venv/bin/python -u nsl.py cv --epochs 200 --folds 3 --strong-aug --shift-eval --dump --seed 0 --shift-aug &
done
wait; echo "$(date "+%m-%d %H:%M:%S") SMALL CV DONE" >> runs/mac_queue.log
