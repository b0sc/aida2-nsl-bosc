#!/bin/zsh
# 19 Dec (Mac): M2 = X19 recipe with all 6 CosFace T2 models (Mac NPCOS s0,s1 + Kaggle rcos x4), DTW 1.5; M2b = same with cos models listed twice (50/50 base:cos, as in coscheck CV).
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=3
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1}/model_seed0.pt@angles,nopose,tcn)
DTW=(--t2-mode knn --dtw 1.5 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
until [ -f runs/NPCOS_s0/model_seed0.pt ] && [ -f runs/NPCOS_s1/model_seed0.pt ]; do sleep 60; done
COS=(runs/NPCOS_s{0,1}/model_seed0.pt@nopose,cos)
for f in runs/kout/rcos/work*/model_seed0.pt(N); do COS+=($f@nopose,cos); done
echo "cos T2 models: ${#COS}"
$P ens.py --t2-only-models $NP $COS --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/M2_X17h_cos6T2.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/M2_X17h_cos6T2.csv | tail -1
$P ens.py --t2-only-models $NP $COS $COS --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/M2b_X17h_cos6x2T2.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/M2b_X17h_cos6x2T2.csv | tail -1
$P - <<'PY'
import csv
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
x15, x19 = L("runs/cands/X15_X14_12T2_6T1.csv"), L("runs/cands/X19_X17h_cosT2.csv")
for n in ("M2_X17h_cos6T2", "M2b_X17h_cos6x2T2"):
    m = L(f"runs/cands/{n}.csv")
    for ref, rn in ((x15, "X15"), (x19, "X19")):
        d = [k for k in m if m[k] != ref[k]]
        print(n, "vs", rn, ": T2 rows", sum(m[k][1] == "recognition" for k in d), "T1 rows", sum(m[k][1] == "translation" for k in d))
PY
exit 0
