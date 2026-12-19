#!/bin/zsh
# 19 Dec (Mac): GRU no-pose T1 seeds 3,4 (hedge to grow X16's GRU T1 members if X16 helps on LB). 2 jobs only.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_NOPOSE=1
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for s in 3 4; do
run GRUT1_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --tau 1 --gamma 1 --t2-mode knn --shift-aug --angles --arch gru --out sub.csv &
done
wait; echo "$(date "+%m-%d %H:%M:%S") GRU T1 s3,s4 DONE" >> runs/mac_queue.log
