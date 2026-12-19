#!/bin/zsh
# 19 Dec (Linux): rounds X29-X33 = X27 recipe with y40 tags; set YW/NSL_Y40_W/NSL_STD_W/NSL_HANDSIG/NSL_DROPSIG/EXTRA_MODELS/OUT from the caller
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1,2,3}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1,2,3}/model_seed0.pt@angles,nopose,tcn)
ANP+=(${=EXTRA_T1}); DTW=(--t2-mode knn --dtw ${DTWW:-1} --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python; EXTRA=(${=EXTRA_MODELS})
COS=(runs/NPCOS_s{0,1,4,5}/model_seed0.pt@nopose,cos runs/kout/rcos/work{0,1,2,3}/model_seed0.pt@nopose,cos runs/kout/rcos2/work{0,1,2,3}/model_seed0.pt@nopose,cos runs/NPCOSYAW_s{8,9}/model_seed0.pt@nopose,cos,yaw runs/kout/ryawfull/work{0,1}/model_seed0.pt@nopose,cos,yaw,y40 $EXTRA)
NP+=(runs/kout/ryawfull/work{2,3}/model_seed0.pt@nopose,yaw,y40)
for f in ${COS%@*} ${ANP%@*}; do [ -f $f ] || echo "MISSING $f"; done; echo "T2 cos ${#COS}, T1 ${#ANP}"
NSL_YAW_W=${YW:-12} NSL_ZFIX=1 NSL_DEYAW=1 NSL_DEYAW_TASK=t1 NSL_SMOOTH=1 NSL_DTW_DEYAW=1 NSL_SHREPAIR=1 NSL_SHREPAIR_TASK=both $P ens.py --t2-only-models $NP $COS --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/${OUT:-X27_X26_yawwt.csv} 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/${OUT:-X27_X26_yawwt.csv} | tail -1
$P -c "
import csv, collections
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
b = L(\"runs/cands/${OUT:-X27_X26_yawwt.csv}\")
for n in (\"X23_X22_smooth\", \"X20_X19_shrepairT2\"):
    a = L(f\"runs/cands/{n}.csv\"); print(\"X24b vs\", n, dict(collections.Counter(r[1] for k, r in b.items() if a[k] != r)))"
