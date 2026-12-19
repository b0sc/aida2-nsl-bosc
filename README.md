# aida2-nsl-bosc: Team BOSC, AiDA 2.0 Nepali Sign Language Research Final

This repository holds Team BOSC's code for the AiDA Impact Challenge 2026 (AiDA 2.0), NSL Research Track, Final round (Kaggle `aida-2026-nsl-final`). The system works from MediaPipe 3D landmarks only:

- **Task 1 (translation):** a signed phrase in, Devanagari text out.
- **Task 2 (recognition):** an isolated sign in, one of 1,498 labels out.

**Team:**
- Siddanta Sodari (team leader, AIDA-2026-0029)
- Rajib Sedai (AIDA-2026-0030)
- Birendra Multiple Campus

> **NDA.** This repository contains no competition data: no `.npz` files, no `train_*.csv` or `test.csv`, and not the official `metric.py`. It contains no notebook outputs and no credentials. Every script prints aggregate numbers only.

## Selected submissions (final picks)

| Pick | Kaggle ref | Public LB | Files |
|---|---|---|---|
| **1. X35b** | 60121542 | **0.18338** | `submission/X35b/` (also `submission/submission_task1.csv`, `submission/submission_task2.csv`) |
| **2. X28** | 60117566 | 0.18254 | `submission/X28/` |

X35b uses the X28 recipe with more model seeds. The gap between them (0.0008) is our measured leaderboard noise floor.

## Repository layout

```
src/
  nsl.py                 core pipeline: features, the 5 encoders, training, CV, submission
  ens.py                 ensembling: T2 kNN + angle-DTW re-rank, T1 MBR phrase retrieval
  dtw_t2.py, hand_sig.py DTW and handshape-codebook signals
  validate_sub.py        submission format checks
  preprocessing/         preprocess.py        (entry point -> nsl.py prep)
  models/                architectures.py     (the 5 variants: convtf, stgcn, gru, tcn, conformer)
  training/              train.py (-> nsl.py full|cv), islr_pretrain_xs.py, pretrain_multi.py (ASL pretraining, T2 only)
  inference/             predict.py           (-> ens.py)
configs/                 variant_A..E_*.yaml  (one config per architecture submission)
scripts/runs/            exact build and training scripts for every submission (build_X27.sh, build_x36.sh, build_rounds.sh, ...)
scripts/                 make_kernel.py (Kaggle notebook packaging), autopilot.py
experiments/             validation and ablation scripts behind the report (CV, label-free test audits)
submission/              the selected Kaggle CSVs, full and split by task
docs/                    final report and presentation
requirements.txt         pinned dependencies
```

## The five architecture variants

| Variant | `--arch` | Encoder | Config | Public LB |
|---|---|---|---|---|
| A | `convtf` | Conv1D + Transformer | `configs/variant_A_convtf.yaml` | 0.0462 |
| B | `stgcn` | ST-GCN | `configs/variant_B_stgcn.yaml` | 0.0238 |
| C | `gru` | BiGRU | `configs/variant_C_gru.yaml` | 0.0316 |
| D | `tcn` | Dilated TCN | `configs/variant_D_tcn.yaml` | 0.0203 |
| E | `conformer` | Conformer | `configs/variant_E_conformer.yaml` | 0.0212 |

The encoder classes are `Net`/`ConvBlock`, `STGCN`, `BiGRU`, `TCN` and `Conformer` in `src/nsl.py`. They are re-exported in `src/models/architectures.py`.

## Setup

1. Install Python 3.12 and the pinned dependencies:

   ```bash
   python3.12 -m venv .venv && . .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Point the code at the competition data and work folder. The data is not included; the official `metric.py` must sit in the data folder.

   ```bash
   export NSL_DATA=/path/to/final-public NSL_WORK=$PWD/work OMP_NUM_THREADS=4
   ```

Training runs on CUDA (Kaggle T4), Apple MPS or CPU.

**Seeds.** They are fixed in code: `nsl.train_model` calls `torch.manual_seed(seed)` and uses `np.random.default_rng(seed)`. `--seeds N` trains seeds 0 to N-1, and `NSL_SEED_OFF` offsets them. Every ensemble member's seed is fixed in its script under `scripts/runs/`.

## Reproducing the architecture submissions (A–E)

```bash
python src/nsl.py full --epochs 200 --seeds 3 --arch convtf    --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn   # A
python src/nsl.py full --epochs 200 --seeds 3 --arch stgcn     --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn   # B
python src/nsl.py full --epochs 200 --seeds 3 --arch gru       --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn   # C
python src/nsl.py full --epochs 200 --seeds 3 --arch tcn       --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn   # D
python src/nsl.py full --epochs 200 --seeds 3 --arch conformer --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn   # E
```

Validation (5-fold CV scored with `metric.py`) uses the same flags with `python src/nsl.py cv --epochs 200 --seed 0 ...`.

## Reproducing the two selected submissions

Both selected submissions ensemble saved models (no-pose, CosFace and camera-turn models for T2; mixed-encoder T1 models). The scripts in `scripts/runs/` expect the trained weights under `runs/` (see Trained weights below) and are run from the repository root with `src/` on the path. The original runs used absolute paths and `../.venv/bin/python`; set the `cd` line and `P=` in the scripts to your checkout and interpreter.

```bash
export PYTHONPATH=$PWD/src

# Pick 1: X35b (public 0.18338)
OUT=X35b.csv EXTRA_T1="" zsh scripts/runs/build_x36.sh

# Pick 2: X28 (public 0.18254)
OUT=X28_X27_a2a3.csv YW=9 NSL_HANDSIG=pcajac:1 NSL_DROPSIG=1 NSL_DROPSIG_MIN1=0 \
  EXTRA_MODELS="runs/DROPSIG_s20/model_seed0.pt@nopose,cos,yaw runs/DROPSIG_s21/model_seed0.pt@nopose,cos,yaw" \
  zsh scripts/runs/build_X27.sh
```

Each build writes the submission to `runs/cands/$OUT` and then runs `src/validate_sub.py` on it.

**Reproducibility check.** Rebuilding X35b with the command above produced a file byte-identical to the submitted one.

### How the weights were trained

Each ensemble member was trained with `src/nsl.py full` plus environment flags:
- `NSL_NOPOSE=1`: drop the pose points
- `--cos`: CosFace head
- `NSL_YAWAUG=25|40`: camera-turn augmentation
- `--init islr_xs.pt`: ASL-pretrained initialisation, T2 only

The exact command for each member is in the training scripts:
- `scripts/runs/mac_*.sh`
- the Kaggle notebook builders (`scripts/make_kernel.py`, `scripts/runs/kr_*` recipes)

## Trained weights

The weights for the two selected submissions (about 800 MB, `runs/**/model_seed0.pt`) are attached to this repository's GitHub release **`weights-final`**:
https://github.com/siddanta-ar1/aida2-nsl-bosc/releases/tag/weights-final

Unpack them at the repository root so that the `runs/...` paths in the build scripts resolve.

## External data

The only external data is the public Google Isolated Sign Language Recognition dataset (Kaggle `asl-signs`). We used it only to pretrain the T2 encoder (`src/training/islr_pretrain_xs.py`). The ASL data stayed on Kaggle. T1 models are trained from scratch on NSL data.

## Documents

- `docs/BOSC_AiDA2026_Final_Report.pdf`: technical report (official template)
- `docs/BOSC_AiDA2026_Final_Presentation.pptx` / `.pdf`: final presentation (official template)

## Development history

The commit history follows the competition timeline, from semifinal to Final. We assembled it on 19 December 2026 from our timestamped working files and versioned backups of `nsl.py` and `ens.py`. Each commit contains the code as it stood at its date.
