#!/bin/zsh
# 17 Dec: Variant A (T1 model, no ASL weights) retrained with camera-realistic aug, 3 seeds in parallel
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NSL_CAMAUG=1
for s in 0 1 2; do ( d=runs/ACAM_s$s; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  NSL_SEED_OFF=$s NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --shift-aug --angles --tau 1 --gamma 1 --t2-mode knn --out sub_ACAM$s.csv > $d/log.txt 2>&1
  echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log ) & done; wait
echo "$(date '+%m-%d %H:%M:%S') ACAM DONE" >> runs/mac_queue.log
