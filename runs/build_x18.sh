#!/bin/zsh
# 19 Dec (Linux): X18 = X17h + test shoulder repair (NSL_SHREPAIR=1)
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1}/model_seed0.pt@angles,nopose,tcn)
DTW=(--t2-mode knn --dtw 2 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
export NSL_SHREPAIR=1
$P ens.py --t2-only-models $NP --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/X18_X17h_shrepair.csv 2>&1 | grep -v Warn | tail -2
$P validate_sub.py runs/cands/X18_X17h_shrepair.csv | tail -1
../.venv/bin/python -c "import csv; A={r[0]:r for r in csv.reader(open('runs/cands/X17h_X15_mixT1_handtrim.csv'))}; B=list(csv.reader(open('runs/cands/X18_X17h_shrepair.csv')))[1:]; import collections; print('X18 vs X17h differing:', collections.Counter(r[1] for r in B if A[r[0]]!=r))"
