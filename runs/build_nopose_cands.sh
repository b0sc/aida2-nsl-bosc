#!/bin/zsh
# After rajibsedai/bosc-final-nopose-a/-b finish: fetch weights, build X13 (T2 no-pose) and X14 (+ T1 no-pose), X3's exact DTW recipe.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
for k in a b; do d=runs/kout/rnp$k; mkdir -p $d; timeout 900 runs/kr.sh kernels output rajibsedai/bosc-final-nopose-$k -p $d >/dev/null 2>&1; echo "nopose-$k: $(find $d -name model_seed0.pt | wc -l) models"; done
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose)
A=(runs/A_convtf/model_seed{0,1,2}.pt@angles)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
$P ens.py --t2-only-models $NP --t1-only-models $A $DTW --out runs/cands/X13_X3_noposeT2.csv 2>&1 | grep -v Warn | tail -1
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --out runs/cands/X14_X3_noposeT2T1.csv 2>&1 | grep -v Warn | tail -1
for f in runs/cands/X13_*.csv runs/cands/X14_*.csv; do $P validate_sub.py $f | tail -1; done
