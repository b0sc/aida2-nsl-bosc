#!/bin/zsh
# 19 Dec (Mac): M1 = X15 + mined T1 sentence windows as extra T2 gallery clips (mine_t1.py, dist<2.5). Also re-checks X15 byte-exact.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=3
d=runs/kout/rnpc
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --out runs/cands/_X15_recheck.csv 2>&1 | grep -v Warn | tail -1 &
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --extra-gallery runs/mined_t1.json --extra-maxdist 2.5 --out runs/cands/M1_X15_minedT1gal.csv 2>&1 | grep -v Warn | tail -2 &
wait
cmp runs/cands/_X15_recheck.csv runs/cands/X15_X14_12T2_6T1.csv && echo "X15 byte-exact OK"
$P validate_sub.py runs/cands/M1_X15_minedT1gal.csv | tail -1
$P - <<'PY'
import csv
a = {r[0]: r[1:] for r in csv.reader(open("runs/cands/X15_X14_12T2_6T1.csv"))}
b = {r[0]: r[1:] for r in csv.reader(open("runs/cands/M1_X15_minedT1gal.csv"))}
d = [k for k in b if k in a and a[k] != b[k]]
print("rows differing from X15:", len(d), "of", len(b), "| recognition:", sum(b[k][0] == "recognition" for k in d))
PY
