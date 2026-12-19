#!/bin/zsh
# 18 Dec (Linux session): X15 = X14 recipe with more no-pose seeds. T2: 6 X14 + NPC2/NPNS s3 (kernel nopose-c) + s4 (Mac). T1: 3 X14 ANP + ANP s3-5 (nopose-c).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc; mkdir -p $d; [ -f $d/work4/model_seed0.pt ] || timeout 900 runs/kr.sh kernels output rajibsedai/bosc-final-nopose-c -p $d >/dev/null 2>&1
echo "nopose-c: $(find $d -name model_seed0.pt | wc -l) models"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
for f in $NP $ANP; do [ -f ${f%@*} ] || { echo "MISSING ${f%@*}"; exit 1; }; done
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --out runs/cands/X15_X14_12T2_6T1.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/X15_X14_12T2_6T1.csv | tail -1
