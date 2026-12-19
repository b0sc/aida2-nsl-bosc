#!/bin/zsh
# 16 Dec: starts by itself after mac_trim.sh. Better ASL weights (0.705), no trimming, so only the weights differ from cv_C2.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
while pgrep -f "runs/mac_trim.sh" >/dev/null; do sleep 30; done
for s in 0 1 2; do ( d=runs/cv_G30_s$s; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --shift-aug --shift-eval --dump --seed $s --init $PWD/pre/asl_gpu30.pt > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log ) & done; wait
echo "$(date '+%m-%d %H:%M:%S') GPU30 DONE" >> runs/mac_queue.log
