#!/bin/zsh
# 16 Dec evening: after mac_trim.sh. Seed 0 of the multi-language weights + the better ASL weights, all with trimming.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_TRIM=1
while pgrep -f "runs/mac_trim.sh" >/dev/null; do sleep 30; done
cvrun(){ d=runs/$1; w=$2; s=$3; shift 3; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
  NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --shift-aug --shift-eval --dump --seed $s --init $PWD/pre/$w.pt "$@" > $d/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log; }
cvrun cv_M256_s0 multi_d256 0 --angles &
NSL_D=384 cvrun cv_M384_s0 multi_d384 0 --angles &
cvrun cv_G30trim_s0 asl_gpu30 0 &
wait
echo "$(date '+%m-%d %H:%M:%S') MULTI DONE" >> runs/mac_queue.log
