#!/bin/zsh
# 19 Dec (Linux, user: do X36): X36 = exact X35b command + EXTRA_T1 (extra no-pose T1 models). OUT/EXTRA_T1 from caller.
cd ~/aida-nsl/final
E="$(for s in 20 21 22 23; do printf "runs/DROPSIG_s$s/model_seed0.pt@nopose,cos,yaw,y40 "; done)$(for m in runs/kout/syaw40more/work*/model_seed0.pt; do printf "$m@nopose,cos,yaw,y40 "; done)$(for m in runs/kout/syaw25m/work*/model_seed0.pt; do printf "$m@nopose,cos,yaw "; done)"
NSL_DROPSIG=1 NSL_DROPSIG_MIN1=0 OUT=$OUT YW=3 NSL_Y40_W=4.5 NSL_STD_W=1 EXTRA_MODELS="$E" EXTRA_T1="$EXTRA_T1" NSL_HANDSIG=pcajac:1 zsh runs/build_rounds.sh 2>&1 | grep -E "VALID|T2 cos|MISSING|rror"
