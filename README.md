# aida2-nsl-bosc

**Landmark-only Nepali Sign Language (NSL) translation and one-shot sign recognition.**
Team BOSC's open-source entry to the **AiDA Impact Challenge 2026 (AiDA 2.0), Research Track**, where the team was selected as a **finalist**.

Built by members of the [Birendra Open Source Club (BOSC)](https://bosc.org.np), Birendra Multiple Campus, Bharatpur, Nepal.

| | |
|---|---|
| **Task 1: translation** | a signed phrase in, Devanagari text out |
| **Task 2: recognition** | an isolated sign in, one of 1,498 labels out (many with only one or a few examples) |
| **Input** | MediaPipe Holistic 3D landmarks only (no video) |
| **Best public score** | 0.18338 (submission X36c, Kaggle `aida-2026-nsl-final`) |
| **Licence** | [MIT](LICENSE) |

> **No competition data here.** The challenge data is under an NDA, so this repository has no landmark files, no training or test tables, no labels or phrases, and not the official `metric.py`, in the files or in the git history. Everything else is here: the code, configs, run scripts, experiments, the selected submissions, the report and slides, and the trained weights. See [docs/DATA.md](docs/DATA.md) for the data format the code expects.

## Documentation

| Read this | To learn |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the pipeline works, step by step, with pointers into the code |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | setup, training, every flag and environment variable, rebuilding the final submissions |
| [docs/DATA.md](docs/DATA.md) | the expected data layout and submission format |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | what each script in `experiments/` tests |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to extend this work, and the rules that keep it NDA-safe |
| `docs/BOSC_AiDA2026_Final_Report.pdf` | the technical report: method, results, ablations |
| `docs/BOSC_AiDA2026_Final_Presentation.pdf` / `.pptx` | final presentation (official template) |
| `docs/TeamBOSC_AiDA2026_NSL_Final.pdf` / `.pptx` | 15-slide findings deck: data faults and repairs, noise floor, final picks |
| `docs/TeamBOSC_AiDA2026_NSL_Pitch.pdf` | pitch deck |

## How it works (short version)

1. **Normalise** each clip: 77 joints (upper-body pose, both hands, 28 face points), centred and scaled by the signer's shoulders.
2. **Featurise** every frame: positions, masked velocities, wrist-relative hand shapes and finger-bend angles (622 numbers per frame).
3. **Encode** the clip with one of five backbones (Conv-Transformer, ST-GCN, BiGRU, TCN, Conformer), trained jointly on a sign head and a phrase bag-of-words head.
4. **Recognise** isolated signs by retrieval: kNN against the training clips, re-ranked by joint-angle DTW and a handshape codebook, averaged over an ensemble.
5. **Translate** phrases by minimum-Bayes-risk retrieval from the training phrase bank, using the competition's own metric as the utility.
6. **Repair** test-time recording faults found by label-free audits (depth convention, camera turn, shoulder misplacement, jitter) before inference.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
git clone https://github.com/b0sc/aida2-nsl-bosc && cd aida2-nsl-bosc
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

export NSL_DATA=/path/to/your/data NSL_WORK=$PWD/work PYTHONPATH=$PWD/src
python src/nsl.py prep                                   # normalise and cache clips
python src/nsl.py cv   --epochs 200 --seed 0  --arch convtf --strong-aug --angles --shift-aug
python src/nsl.py full --epochs 200 --seeds 3 --arch convtf --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn
python src/validate_sub.py $NSL_WORK/submission.csv
```

Training runs on CUDA, Apple MPS or CPU. Full instructions, including rebuilding the two final submissions from the released weights: [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Results

### Selected submissions (final picks)

| Pick | Kaggle ref | Public LB | Files |
|---|---|---|---|
| **1. X36c** | 60126371 | **0.18338** | `submission/X36c/` (also `submission/submission_task1.csv`, `submission/submission_task2.csv`) |
| **2. X28** | 60117566 | 0.18254 | `submission/X28/` |

X36c = X35b (ref 60121542, public 0.18338) plus 14 more translation (T1) seeds: 33 T1 models (Conformer, TCN, GRU), with Task 2 unchanged. It changed 4 of 50 Task 1 answers and scored the same as X35b. X35b is the X28 recipe with 14 more Task 2 seeds; the X28 → X35b gap (0.0008) is our measured leaderboard noise floor.

### Single-architecture submissions

| Variant | `--arch` | Encoder | Config | Public LB |
|---|---|---|---|---|
| A | `convtf` | Conv1D + Transformer | `configs/variant_A_convtf.yaml` | 0.0462 |
| B | `stgcn` | ST-GCN | `configs/variant_B_stgcn.yaml` | 0.0238 |
| C | `gru` | BiGRU | `configs/variant_C_gru.yaml` | 0.0316 |
| D | `tcn` | Dilated TCN | `configs/variant_D_tcn.yaml` | 0.0203 |
| E | `conformer` | Conformer | `configs/variant_E_conformer.yaml` | 0.0212 |

The final picks combine many such models with retrieval-style decoding and the test-time repairs; see the technical report for how each step contributed.

## Repository layout

```
src/
  nsl.py                  core pipeline: preprocessing, features, the 5 encoders, training, CV, submission (CLI: prep | cv | full | pretrain)
  ens.py                  ensembling: T2 kNN + angle-DTW re-rank, T1 MBR phrase retrieval
  dtw_t2.py               joint-angle DTW for Task 2 re-ranking
  hand_sig.py             handshape codebook / hand-curve signals
  validate_sub.py         submission format checks
  preprocessing/          preprocess.py        thin entry point -> nsl.py prep
  models/                 architectures.py     re-exports the 5 encoder classes
  training/               train.py (-> nsl.py full|cv), islr_pretrain_xs.py, pretrain_multi.py (ASL pretraining, Task 2 only)
  inference/              predict.py           thin entry point -> ens.py
configs/                  variant_A..E_*.yaml  exact command and settings of each architecture submission
scripts/
  setup_workdir.sh        recreates the flat working folder the run recipes expect
  make_kernel.py          packages nsl.py jobs as private Kaggle GPU notebooks
  autopilot.py            unattended wait-validate-submit loop used on 15 Dec
  runs/                   exact build and training recipes for every submission (build_*.sh, mac_*.sh, ...)
experiments/              validation, audit and ablation scripts behind the report (index: docs/EXPERIMENTS.md)
submission/               the two selected Kaggle CSVs, full and split by task
docs/                     documentation, technical report, slides
```

## Trained weights

The 95 checkpoints used by the final submissions (about 840 MB, `runs/**/model_seed0.pt`) are attached to the release [**`weights-final`**](https://github.com/b0sc/aida2-nsl-bosc/releases/tag/weights-final) as `bosc_weights_final.tar`. Unpack it in the working folder so the `runs/...` paths in the recipes resolve.

## External data

Only the public [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) dataset (ASL), used to pretrain the Task 2 encoder. Task 1 models are trained from scratch on NSL data.

## Team

- **Siddanta Sodari**, team lead
- **Rajib Sedai**

Birendra Open Source Club, Birendra Multiple Campus (Tribhuvan University), Bharatpur, Chitwan, Nepal.

## Development history

The commit history follows the competition timeline, from the semifinal to the Final. It was assembled on 19 December 2026 from the team's timestamped working files and versioned backups of `nsl.py` and `ens.py`; each commit holds the code as it stood on that date.

## Citing

If this code helps your work, please cite it using [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## Licence

[MIT](LICENSE). The competition data is not covered by this licence and is not distributed here.
