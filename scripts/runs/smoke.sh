#!/bin/zsh
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1
for a in convtf tcn stgcn gru conformer; do
  ( s=$(date +%s); NSL_WORK=$PWD/runs/smoke_$a ../.venv/bin/python -u nsl.py full --epochs 1 --seeds 1 --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn --arch $a --out sub.csv > runs/smoke_$a/log.txt 2>&1; echo "$a exit $? $(( $(date +%s)-s ))s" >> runs/smoke_done.txt ) &
done
wait
