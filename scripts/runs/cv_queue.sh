#!/bin/zsh
# Report CVs (5-fold, shifted hold-outs). Mac: tcn + gru after Mac training ends. Kaggle: stgcn + conformer after each training kernel ends.
cd ~/aida-nsl/final
export NSL_DATA=$PWD/data/final-public PYTHONUNBUFFERED=1
K=(uvx --python 3.12 --with six kaggle)
CV=(cv --epochs 200 --strong-aug --angles --shift-aug --shift-eval)
log(){ echo "$(date '+%m-%d %H:%M:%S') cvq $*" >> runs/autopilot.log; }
st(){ "${K[@]}" kernels status $1 2>&1 | grep -oE "KernelWorkerStatus\.[A-Z_]+" | cut -d. -f2; }
mac=0; kst=0; kco=0
while (( mac + kst + kco < 3 )); do
  if (( !mac )) && [ $(grep -c exit runs/mac_done.txt 2>/dev/null || echo 0) -ge 2 ]; then
    for a in tcn gru; do (NSL_WORK=$PWD/runs/cv_$a ../.venv/bin/python -u nsl.py $CV --arch $a > runs/cv_$a/log.txt 2>&1; log "cv $a exit $?") & done
    log "started Mac CV tcn+gru"; mac=1
  fi
  if (( !kst )) && [[ "$(st siddantasodari/bosc-final-stgcn)" == (COMPLETE|ERROR) ]]; then
    "${K[@]}" kernels push -p runs/k_cv_stgcn >/dev/null 2>&1; log "pushed kernel bosc-final-cv-stgcn"; kst=1
  fi
  if (( !kco )) && [[ "$(st siddantasodari/bosc-final-gru-conformer)" == (COMPLETE|ERROR) ]]; then
    "${K[@]}" kernels push -p runs/k_cv_conf >/dev/null 2>&1; log "pushed kernel bosc-final-cv-conformer"; kco=1
  fi
  sleep 120
done
wait
log "CV queue done"
