#!/bin/zsh
# 19 Dec 22:1x (Linux, user: use all resources): X36 extra GRU no-pose T1 seeds 5,6 on Mac CPU (GPU busy with conf/tcn).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_NOPOSE=1 NSL_DEVICE=cpu
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for s in 5 6; do
run GRUT1_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --tau 1 --gamma 1 --t2-mode knn --shift-aug --angles --arch gru --out sub.csv &
done
wait; echo "$(date "+%m-%d %H:%M:%S") X36 GRU T1 s5,s6 DONE" >> runs/mac_queue.log
