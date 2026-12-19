#!/bin/zsh
# 19 Dec (Linux): X21 = X20 with 12 CosFace T2 models (NPCOS s0,s1,s4,s5 + kr_cos + kr_cos2)
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
d=runs/kout/rnpc
g=runs/kout/rgru
echo "conf/tcn (Mac): $(ls runs/{CONFORMER,TCN}T1_s{0,1}/model_seed0.pt 2>/dev/null | wc -l) models"; MG=(); for s in 3 4; do [ -f runs/GRUT1_s$s/model_seed0.pt ] && MG+=(runs/GRUT1_s$s/model_seed0.pt@angles,nopose,gru); done; echo "Mac GRU extra: ${#MG}"
NP=(runs/kout/rnpa/work{0,1,2}/model_seed0.pt@nopose runs/kout/rnpb/work{0,1,2}/model_seed0.pt@nopose $d/work{0,1}/model_seed0.pt@nopose runs/NPC2_s4/model_seed0.pt@nopose runs/NPNS_s4/model_seed0.pt@nopose runs/NPC2_s5/model_seed0.pt@nopose runs/NPNS_s5/model_seed0.pt@nopose)
ANP=(runs/kout/rnpa/work3/model_seed0.pt@angles,nopose runs/kout/rnpb/work{3,4}/model_seed0.pt@angles,nopose $d/work{2,3,4}/model_seed0.pt@angles,nopose $g/work{0,1,2}/model_seed0.pt@angles,nopose,gru $MG runs/CONFORMERT1_s{0,1}/model_seed0.pt@angles,nopose,conformer runs/TCNT1_s{0,1}/model_seed0.pt@angles,nopose,tcn)
DTW=(--t2-mode knn --dtw 1.5 --dtw-palm 2 --dtw-noelbow --dtw-spread --dtw-trim --t1-dtw 0.5)
P=../.venv/bin/python
until grep -q "NPCOS s4,s5 DONE" runs/mac_queue.log; do sleep 60; done
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
for i in {1..60}; do s=$(runs/kr.sh kernels status rajibsedai/bosc-final-cos-full2 2>&1 | tail -1); [[ $s == *COMPLETE* ]] && break; [[ $s == *ERROR* || $s == *CANCEL* ]] && { echo "$s"; break; }; sleep 120; done
mkdir -p runs/kout/rcos2; [ -f runs/kout/rcos2/work3/model_seed0.pt ] || timeout 900 runs/kr.sh kernels output rajibsedai/bosc-final-cos-full2 -p runs/kout/rcos2 >/dev/null 2>&1
COS=(runs/NPCOS_s{0,1,4,5}/model_seed0.pt@nopose,cos)
for f in runs/kout/rcos/work*/model_seed0.pt(N) runs/kout/rcos2/work*/model_seed0.pt(N); do COS+=($f@nopose,cos); done
for f in ${COS%@*}; do [ -f $f ] || echo "MISSING $f"; done
echo "cos T2 models: ${#COS}"
NSL_SHREPAIR=1 NSL_SHREPAIR_TASK=t2 $P ens.py --t2-only-models $NP $COS --t1-only-models $ANP $DTW --t1-dtw-trim hand --out runs/cands/X21_X20_12cos.csv 2>&1 | grep -v Warn | tail -1
$P validate_sub.py runs/cands/X21_X20_12cos.csv | tail -1
../.venv/bin/python -c "
import csv, collections
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
a, b = L('runs/cands/X20_X19_shrepairT2.csv'), L('runs/cands/X21_X20_12cos.csv')
print('X21 vs X20:', dict(collections.Counter(r[1] for k, r in b.items() if a[k] != r)))"
