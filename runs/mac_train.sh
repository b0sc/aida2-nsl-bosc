#!/bin/zsh
# Mac MPS: Variant A (convtf) and D (tcn), full train 200 epochs x 3 seeds, in parallel.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1
COMMON=(--epochs 200 --seeds 3 --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn)
(NSL_WORK=$PWD/runs/A_convtf ../.venv/bin/python -u nsl.py full $COMMON --arch convtf --out sub_A_convtf.csv > runs/A_convtf/log.txt 2>&1; echo "A exit $?" >> runs/mac_done.txt) &
(NSL_WORK=$PWD/runs/D_tcn ../.venv/bin/python -u nsl.py full $COMMON --arch tcn --out sub_D_tcn.csv > runs/D_tcn/log.txt 2>&1; echo "D exit $?" >> runs/mac_done.txt) &
wait
