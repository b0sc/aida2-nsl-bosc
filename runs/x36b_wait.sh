#!/bin/zsh
# 19 Dec (Linux): wait for Kaggle X36 T1 kernels (stop 23:20 NPT), download, build X36b = X35b + all extra T1 (Mac s4,s5 + Kaggle s6-s9 that landed)
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; cd ~/aida-nsl/final
st() { if [ $1 = sid ]; then uvx --python 3.12 --with six kaggle kernels status siddantasodari/bosc-final-x36-t1sid 2>&1; else bash runs/kr.sh kernels status rajibsedai/bosc-final-x36-t1raj 2>&1; fi | tail -1; }
done_sid=0; done_raj=0
while [ $(date +%H%M) -lt 2320 ]; do
  for k in sid raj; do eval "d=\$done_$k"; [ $d = 1 ] && continue; s=$(st $k)
    if echo "$s" | grep -qi complete; then mkdir -p runs/kout/x36$k
      if [ $k = sid ]; then uvx --python 3.12 --with six kaggle kernels output siddantasodari/bosc-final-x36-t1sid -p runs/kout/x36$k >/dev/null 2>&1; else bash runs/kr.sh kernels output rajibsedai/bosc-final-x36-t1raj -p runs/kout/x36$k >/dev/null 2>&1; fi
      eval "done_$k=1"; echo "$(date +%H:%M) $k complete: $(ls runs/kout/x36$k/work*/model_seed0.pt 2>/dev/null | wc -l) models"
    elif echo "$s" | grep -qiE "error|cancel"; then eval "done_$k=1"; echo "$(date +%H:%M) $k FAILED: $s"; fi
  done
  [ $done_sid = 1 ] && [ $done_raj = 1 ] && break; sleep 45
done
X=""; for a in CONFORMER TCN; do for s in 4 5; do f=runs/${a}T1_s$s/model_seed0.pt; [ -f $f ] && X+="$f@angles,nopose,${(L)a} "; done; done
for k in sid raj; do for i in 0 1 2 3; do f=runs/kout/x36$k/work$i/model_seed0.pt; a=conformer; [ $i -ge 2 ] && a=tcn; [ -f $f ] && X+="$f@angles,nopose,$a "; done; done
echo "$(date +%H:%M) extra T1 models: $(echo $X | wc -w)"
OUT=X36b_X35b_allT1.csv EXTRA_T1="$X" zsh runs/build_x36.sh
../.venv/bin/python -c "
import csv, collections
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
a = L(\"runs/cands/X36b_X35b_allT1.csv\")
for n in (\"X35b_X35_allseeds\", \"X28_X27_a2a3\"):
    b = L(f\"runs/cands/{n}.csv\"); print(\"X36b vs\", n, dict(collections.Counter(r[1] for k, r in a.items() if b[k] != r)))"
