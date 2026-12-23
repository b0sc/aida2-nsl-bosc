# Reproducing the results

You need an authorised copy of the competition data (see [DATA.md](DATA.md)). Without it you can still read and run the code on data in the same format, and use the trained weights for inference on your own landmark clips.

## 1. Environment

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # torch, numpy, pandas, scipy (pinned)
export NSL_DATA=/path/to/final-public      # must also contain the official metric.py
export NSL_WORK=$PWD/work                  # cache, weights, CV dumps, submissions
export PYTHONPATH=$PWD/src
export OMP_NUM_THREADS=4
```

The device is picked automatically: CUDA (the Final runs used a Kaggle T4), then Apple MPS, then CPU. Force one with `NSL_DEVICE=cpu|mps|cuda`.

## 2. Preprocess once

```bash
python src/nsl.py prep          # or: python src/preprocessing/preprocess.py
```

## 3. Train and validate a single architecture (variants A–E)

```bash
# 5-fold cross-validation, scored with metric.py (prints aggregate scores only)
python src/nsl.py cv   --epochs 200 --seed 0  --arch convtf --strong-aug --angles --shift-aug

# Train on all data and write a submission
python src/nsl.py full --epochs 200 --seeds 3 --arch convtf --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn
```

Swap `--arch` for `stgcn`, `gru`, `tcn` or `conformer` to get variants B–E; each has a config in `configs/` that records its exact command and settings. Public leaderboard scores of the single-architecture submissions are in the main README.

Useful flags (all listed in `python src/nsl.py full --help`):

| Flag | Effect |
|---|---|
| `--arch` | encoder backbone |
| `--cos`, `--cos-m` | CosFace sign head and its margin |
| `--angles` | add finger-joint bend angles to the features |
| `--strong-aug`, `--aug2`, `--shift-aug`, `--mirror` | augmentation sets |
| `--t1w` | weight of the Task 1 bag-of-words loss |
| `--adv` | weight of the signer adversary |
| `--init FILE` | start from a pretrained encoder (ASL pretraining, Task 2 only) |
| `--tau`, `--gamma` | Task 1 MBR temperature and length normalisation |
| `--t2-mode` | Task 2 decision rule (`knn`, `knn+assign`, ...) |
| `--load` | reuse `model_seed*.pt` from `NSL_WORK` instead of training |
| `--dump` (cv) | save fold embeddings and word logits to `NSL_WORK/oof<tag>.npz` for the experiments |
| `--amp`, `--prefetch` | mixed precision and background batch building (same data stream) |

**Seeds.** `--seeds N` trains seeds 0 to N-1 (internally offset by 1000); `NSL_SEED_OFF` shifts them further. Every ensemble member's seed is fixed in its script under `scripts/runs/`.

## 4. Environment flags

Behaviour that was added during the Final round is switched by environment variables so that older commands keep producing identical output:

| Variable | Effect |
|---|---|
| `NSL_NOPOSE=1` | ignore the pose points (test pose was misregistered) |
| `NSL_YAWAUG=25\|40` | camera-turn augmentation up to that many degrees |
| `NSL_CAMAUG=1` | camera-shift augmentation |
| `NSL_NCE=<w>`, `NSL_NCE_T` | supervised contrastive loss weight and temperature |
| `NSL_DROPSIG=1`, `NSL_DROPSIG_MIN1/2` | drop training clips of signers with few clips |
| `NSL_TRIM=1` | trim idle frames at clip start and end |
| `NSL_ZFIX=1` | test depth-convention repair |
| `NSL_DEYAW=1` (+ `_TASK`, `_MODE`, `_FRAC`), `NSL_DTW_DEYAW=1` | test camera-turn repair |
| `NSL_SHREPAIR=1` (+ `_TASK`) | test shoulder repair |
| `NSL_POSEFIX=1` (+ `_TASK`, `_ELBOW`) | earlier pose repair |
| `NSL_SMOOTH=<sigma>` (+ `_TASK`) | temporal smoothing of test clips |
| `NSL_HANDSIG=kind:lambda`, `NSL_HANDSIG_ROT` | handshape codebook re-rank in `ens.py` |
| `NSL_YAW_W`, `NSL_Y40_W`, `NSL_STD_W` | ensemble weights of yaw-augmented and standard Task 2 models in `ens.py` |
| `NSL_SHIFT2/3`, `NSL_SHCV`, `NSL_YAWCV`, `NSL_ZCV`, `NSL_MV` | simulate test conditions on CV hold-outs |
| `NSL_D` | embedding width (default 256) |

## 5. Rebuilding the two selected submissions

Both selected submissions ensemble many saved models. Their weights (about 840 MB) are attached to this repository's release **`weights-final`** as `bosc_weights_final.tar`.

The recipes in `scripts/runs/` were written for the flat working folder the team used: `nsl.py`, `ens.py`, etc. at the top, recipes under `runs/`, weights under `runs/<name>/`, and a virtualenv at `../.venv`. Recreate it with:

```bash
scripts/setup_workdir.sh ~/aida-nsl/final       # links src/*.py and scripts/runs/*.sh into place
python3.12 -m venv ~/aida-nsl/.venv && ~/aida-nsl/.venv/bin/pip install -r requirements.txt
cd ~/aida-nsl/final
gh release download weights-final -R b0sc/aida2-nsl-bosc && tar xf bosc_weights_final.tar
export NSL_DATA=/path/to/final-public NSL_WORK=$PWD/work
```

Then, from that folder:

```bash
# Pick 1: X36c (public 0.18338) = X35b + 14 extra no-pose T1 models
X="$(for a in CONFORMER TCN; do for s in 4 5; do printf "runs/${a}T1_s$s/model_seed0.pt@angles,nopose,${(L)a} "; done; done)runs/GRUT1_s5/model_seed0.pt@angles,nopose,gru runs/GRUT1_s6/model_seed0.pt@angles,nopose,gru"
for k in sid raj; do for i in 0 1 2 3; do a=conformer; [ $i -ge 2 ] && a=tcn; X+=" runs/kout/x36$k/work$i/model_seed0.pt@angles,nopose,$a"; done; done
OUT=X36c.csv EXTRA_T1="$X" zsh runs/build_x36.sh

# X35b (public 0.18338, the earlier pick): the same command with EXTRA_T1=""

# Pick 2: X28 (public 0.18254)
OUT=X28_X27_a2a3.csv YW=9 NSL_HANDSIG=pcajac:1 NSL_DROPSIG=1 NSL_DROPSIG_MIN1=0 \
  EXTRA_MODELS="runs/DROPSIG_s20/model_seed0.pt@nopose,cos,yaw runs/DROPSIG_s21/model_seed0.pt@nopose,cos,yaw" \
  zsh runs/build_X27.sh
```

The commands use zsh syntax (`${(L)a}`, `${=VAR}`), so run them in zsh. Each build writes `runs/cands/$OUT` and runs `validate_sub.py` on it. Rebuilding X35b this way produced a file byte-identical to the submitted one.

The `@tags` after each model path tell `ens.py` how that model was trained (`nopose`, `cos`, `yaw`, `y40`, `angles`, and the architecture) so it builds matching features.

### How each ensemble member was trained

Every member was trained with `src/nsl.py full` plus environment flags (`NSL_NOPOSE=1`, `--cos`, `NSL_YAWAUG=25|40`, `--init islr_xs.pt` for Task 2). The exact command for each one is in:

- `scripts/runs/mac_*.sh`: runs on the team's Mac (MPS);
- `scripts/make_kernel.py`: packages `nsl.py` jobs into private Kaggle GPU notebooks (`python scripts/make_kernel.py OUT_DIR SLUG "full --epochs 200 --arch stgcn ..."`);
- `scripts/autopilot.py`: the unattended loop that waited for each run, validated it and submitted it on 15 December.
