#!/bin/zsh
cd ~/aida-nsl/final; K=~/aida-nsl/.venv/bin/kaggle
while true; do s=$($K kernels status siddantasodari/bosc-final-yaw40-more 2>&1); echo "$(date +%H:%M) $s"; echo "$s" | grep -qE "RUNNING|QUEUED" || break; sleep 240; done
mkdir -p runs/kout/syaw40m; $K kernels output siddantasodari/bosc-final-yaw40-more -p runs/kout/syaw40m > /dev/null 2>&1
ls runs/kout/syaw40m/work*/model_seed0.pt
