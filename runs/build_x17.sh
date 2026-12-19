#!/bin/zsh
# 19 Dec (Linux session): X17 = X15 T2 + mixed-encoder T1 (convtf x6, GRU kernel x3 + Mac GRUT1_s3/s4, conformer x2, tcn x2 trained on the Mac, runs/mac_ct.sh).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1}/model_seed0.pt@angles,nopose,tcn)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
for f in $NP $ANP; do [ -f ${f%@*} ] || { echo "MISSING ${f%@*}"; exit 1; }; done
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --out runs/cands/X17_X15_mixT1.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/X17_X15_mixT1.csv | tail -1
../.venv/bin/python - <<'PY'
import csv
a = {r[0]: r[1:] for r in csv.reader(open("runs/cands/X15_X14_12T2_6T1.csv"))}
b = {r[0]: r[1:] for r in csv.reader(open("runs/cands/X17_X15_mixT1.csv"))}
print("rows differing from X15:", sum(a[k] != b[k] for k in b if k in a), "of", len(b))
PY
# X17h = X17 + T1 DTW on hand-trimmed clips (nsl.trim_hand; fixcv all-4 ensemble +0.005, single encoders -0.000/-0.001)
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/X17h_X15_mixT1_handtrim.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/X17h_X15_mixT1_handtrim.csv | tail -1
../.venv/bin/python -c "
import csv
A={r[0]:r for r in csv.reader(open('runs/cands/X17_X15_mixT1.csv'))}; B=list(csv.reader(open('runs/cands/X17h_X15_mixT1_handtrim.csv')))
print('X17h rows differing from X17:', sum(A[r[0]]!=r for r in B[1:]))"
