#!/bin/zsh
# 19 Dec (Linux session, user: use the Mac GPU): no-pose T1 Conformer + TCN, seeds 2,3 (replaces Siddanta request runs/ks_t1). No ISLR init (T1 rule).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_NOPOSE=1
run() { d=runs/$1; shift; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  env NSL_WORK=$PWD/$d "$@" > $d/log.txt 2>&1; echo "$(date "+%m-%d %H:%M:%S") $d exit $?" >> runs/mac_queue.log; }
for arch in conformer tcn; do for s in 2 3; do
run ${(U)arch}T1_s$s NSL_SEED_OFF=$s ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 1 --strong-aug --tau 1 --gamma 1 --t2-mode knn --shift-aug --angles --arch $arch --out sub.csv &
done; done
wait; echo "$(date "+%m-%d %H:%M:%S") CONF/TCN T1 s2,s3 DONE" >> runs/mac_queue.log
