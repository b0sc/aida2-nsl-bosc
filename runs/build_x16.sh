#!/bin/zsh
# 19 Dec (Linux session): X16 = X15 + 3 BiGRU T1 no-pose models (kernel rajibsedai/bosc-final-gru-t1) as extra T1-only members.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru; mkdir -p $g; [ -f $g/work2/model_seed0.pt ] || timeout 900 runs/kr.sh kernels output rajibsedai/bosc-final-gru-t1 -p $g >/dev/null 2>&1
echo "gru-t1: $(find $g -name model_seed0.pt | wc -l) models"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
for f in $NP $ANP; do [ -f ${f%@*} ] || { echo "MISSING ${f%@*}"; exit 1; }; done
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --out runs/cands/X16_X15_plusGRU_T1.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/X16_X15_plusGRU_T1.csv | tail -1
../.venv/bin/python - <<'PY'
import csv
a = {r[0]: r[1:] for r in csv.reader(open("runs/cands/X15_X14_12T2_6T1.csv"))}
b = {r[0]: r[1:] for r in csv.reader(open("runs/cands/X16_X15_plusGRU_T1.csv"))}
print("rows differing from X15:", sum(a[k] != b[k] for k in b if k in a), "of", len(b))
PY
