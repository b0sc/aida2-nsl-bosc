#!/bin/zsh
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1
for a in tcn gru; do (NSL_WORK=$PWD/runs/cv_$a ../.venv/bin/python -u nsl.py cv --epochs 200 --strong-aug --angles --shift-aug --shift-eval --arch $a > runs/cv_$a/log.txt 2>&1; echo "$(date '+%m-%d %H:%M:%S') cv $a exit $?" >> runs/autopilot.log) & done
wait
