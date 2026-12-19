#!/bin/zsh
# After bosc-final-cam / bosc-final-m256cam finish: fetch weights, build candidates on X7's DTW recipe (one factor each).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=2
K="uvx --python 3.12 --with six kaggle"
for k in bosc-final-cam bosc-final-m256cam; do mkdir -p runs/kout/$k; timeout 600 uvx --python 3.12 --with six kaggle kernels output siddantasodari/$k -p runs/kout/$k > /dev/null 2>&1; echo "$k: $(find runs/kout/$k -name 'model_seed0.pt' | wc -l) models"; done
CAM=($(find runs/kout/bosc-final-cam -name model_seed0.pt | sort))
M=($(find runs/kout/bosc-final-m256cam -name model_seed0.pt | sort | sed 's/$/@angles/'))
C2=(runs/C2_full/model_seed{0,1,2}.pt); NS=(runs/C2ns_full/model_seed{0,1,2}.pt); A=(runs/A_convtf/model_seed{0,1,2}.pt@angles)
D=(--t1-only-models $A --t2-mode knn --dtw 2 --dtw-palm 1 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
[ ${#CAM} -eq 3 ] && $P ens.py --t2-only-models $CAM $NS $D --out runs/cands/X8_cam3_ns3_palm1.csv 2>&1 | tail -1
[ ${#M} -eq 3 ] && $P ens.py --t2-only-models $M $NS $D --out runs/cands/X9_m256cam3_ns3_palm1.csv 2>&1 | tail -1
for f in runs/cands/X8_*.csv runs/cands/X9_*.csv; do [ -f $f ] && $P validate_sub.py $f | tail -1; done
