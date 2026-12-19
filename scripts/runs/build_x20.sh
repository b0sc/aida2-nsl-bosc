#!/bin/zsh
# 19 Dec (Linux): X20 = X19 (6 cos T2, DTW 1.5, X17h T1) + shoulder repair on T2 test clips only
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1}/model_seed0.pt@angles,nopose,tcn)
DTW=(--t2-mode knn --dtw 1.5 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
COS=(runs/NPCOS_s{0,1}/model_seed0.pt@nopose,cos runs/kout/rcos/work{0,1,2,3}/model_seed0.pt@nopose,cos)
NSL_SHREPAIR=1 NSL_SHREPAIR_TASK=t2 $P ens.py --t2-only-models $NP $COS --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/X20_X19_shrepairT2.csv 2>&1 | grep -v Warn | tail -2
$P validate_sub.py runs/cands/X20_X19_shrepairT2.csv | tail -1
../.venv/bin/python - <<'PY'
import csv, collections
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
x20 = L("runs/cands/X20_X19_shrepairT2.csv")
for n in ("X15_X14_12T2_6T1", "X17h_X15_mixT1_handtrim", "X19_X17h_cosT2", "X19s_X18_cosT2"):
    o = L(f"runs/cands/{n}.csv"); print(f"X20 vs {n}:", dict(collections.Counter(r[1] for k, r in x20.items() if o[k] != r)))
PY
