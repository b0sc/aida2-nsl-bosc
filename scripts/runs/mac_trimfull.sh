#!/bin/zsh
# 16 Dec: after mac_multi.sh, train the trimmed ASL model on all data (part of the next candidate)
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NSL_TRIM=1
while pgrep -f "runs/mac_multi.sh" >/dev/null; do sleep 30; done
d=runs/C2trim_full; mkdir -p $d; ln -sf $PWD/work/cache.pt $d/cache.pt
NSL_WORK=$PWD/$d ../.venv/bin/python -u nsl.py full --epochs 200 --seeds 3 --strong-aug --shift-aug --tau 1 --gamma 1 --t2-mode knn --init $HOME/aida-nsl/v10/work_C2/islr_xs.pt --out sub_C2trim.csv > $d/log.txt 2>&1
echo "$(date '+%m-%d %H:%M:%S') $d exit $?" >> runs/mac_queue.log
