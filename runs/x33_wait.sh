#!/bin/zsh
# 19 Dec (Linux): wait for siddantasodari/bosc-final-yaw40-more, fetch, build X33 = X31 + s12-15 (y40)
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
cd ~/aida-nsl/final
K="uvx --python 3.12 --with six kaggle"
for i in $(seq 1 120); do st=$(${=K} kernels status siddantasodari/bosc-final-yaw40-more 2>&1 | tail -1); echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 30; done
echo "$(date +%H:%M) $st"
mkdir -p runs/kout/syaw40more; ${=K} kernels output siddantasodari/bosc-final-yaw40-more -p runs/kout/syaw40more >/dev/null 2>&1
M=($(ls runs/kout/syaw40more/work*/model_seed0.pt 2>/dev/null)); echo "models fetched: ${#M}"
[ ${#M} -eq 0 ] && exit 1
E="$(for s in 20 21 22 23; do printf "runs/DROPSIG_s$s/model_seed0.pt@nopose,cos,yaw,y40 "; done)$(for m in $M; do printf "$m@nopose,cos,yaw,y40 "; done)"
n40=$((8 + ${#M}))
export NSL_DROPSIG=1 NSL_DROPSIG_MIN1=0
OUT=X33_X31_all40.csv YW=0.5 NSL_Y40_W=$(python3 -c "print(2/$n40)") NSL_STD_W=0.04167 EXTRA_MODELS="$E" NSL_HANDSIG=mix:2:2 zsh runs/build_rounds.sh 2>&1 | grep -E "VALID|T2 cos|MISSING|Error"
../.venv/bin/python -c "
import csv
L = lambda f: {r[0]: r for r in list(csv.reader(open(f)))[1:]}
a, b, c = (L(f\"runs/cands/{n}.csv\") for n in (\"X33_X31_all40\", \"X31_X30_more40\", \"X28_X27_a2a3\"))
print(\"X33 vs X31\", sum(a[k] != b[k] for k in a), \"rows; vs X28\", sum(a[k] != c[k] for k in a), \"rows\")"
