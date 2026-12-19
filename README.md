# Landmark-Only Nepali Sign Language Translation and Recognition

**Team BOSC · AiDA Impact Challenge 2026 (AiDA 2.0) · NSL Research Track, finalist**

This repository has the code for our system. It translates Nepali Sign Language (NSL) into text and recognises isolated signs, using **only MediaPipe 3D landmarks**: no RGB video, no audio.

| Task | Input | Output | Metric |
|---|---|---|---|
| **T1: Translation** | Signed phrase (landmarks) | Devanagari Nepali text | 0.4 BLEU-4 + 0.3 ROUGE-L + 0.3 chrF++ |
| **T2: Recognition** | Isolated sign (landmarks) | One of 1,498 labels | 0.4 Accuracy + 0.6 Macro F1 |

The final score is the mean of the T1 and T2 scores.

> [!IMPORTANT]
> **No competition data is included.** The dataset, its labels and phrases, and the official `metric.py` are covered by the AiDA 2026 Research Track NDA. Every script prints aggregate numbers only.

---

## Highlights

- **1st place in the semifinal** (private leaderboard 0.12556).
- **Final round: 0.0462 → 0.1834 public.** The gain came from finding faults in the test recordings and repairing them without labels, not from larger models.
- **Five encoders compared under controlled conditions.** Features, heads, training and decoding are identical across variants; only the temporal encoder changes.
- **Small models (0.7–3.8M parameters).** They run on landmarks alone, so they suit on-device use and keep video private.

## Results (Kaggle `aida-2026-nsl-final`, public leaderboard)

| Submission | Description | Public LB |
|---|---|:-:|
| Variant A | Conv1D + Transformer | 0.0462 |
| Variant B | ST-GCN | 0.0238 |
| Variant C | BiGRU | 0.0316 |
| Variant D | Dilated TCN | 0.0203 |
| Variant E | Conformer | 0.0212 |
| X15 | Pose-free encoders + angle-DTW re-ranking | 0.1509 |
| X28 ★ | X15 + label-free repairs of the test recordings | 0.1825 |
| **X35b ★** | X28 recipe with more model seeds | **0.1834** |

★ = our two selected final submissions. X35b and X28 differ only in seeds, so the gap between them (0.0008) is our measured leaderboard noise floor.

**Pitch deck:** [`docs/TeamBOSC_AiDA2026_NSL_Pitch.pdf`](docs/TeamBOSC_AiDA2026_NSL_Pitch.pdf) (13 slides, 5-minute final presentation).

## Method

**1. Features.**
- 77 joints per frame: 7 upper-body, 2×21 hand, 28 face.
- Normalised to the shoulders.
- Resampled using detected frames only.
- 622 features per frame: positions, masked velocities, wrist-relative hand shape, finger-bend angles.

**2. One shared encoder for both tasks.** Five interchangeable backbones are selected with `--arch convtf | stgcn | gru | tcn | conformer`.

**3. Recognition as one-shot retrieval.** Centred cosine k-NN over the training gallery, re-ranked by training-free joint-angle DTW. This suits the data: 88.7% of classes have a single example.

**4. Translation as phrase retrieval.** A bag-of-words head scores every training phrase. Minimum-Bayes-risk selection then picks the phrase, with the competition metric as its utility.

**5. Label-free test-condition repairs.**
- Drop the misregistered pose points.
- Re-anchor the shoulders on the face.
- Convert depth to the training convention.
- Smooth the frame-to-frame jitter.
- Train with camera-turn augmentation and de-yaw the test clips.

We reproduced each repair's fault on held-out training clips and kept the repair only when it recovered the measured loss.

## Repository Structure

```
.
├── nsl.py                    # Core pipeline: preprocessing, 5 encoders, training, CV, submission
├── ens.py                    # Model ensembling: T2 kNN + DTW, T1 MBR retrieval
├── dtw_t2.py, hand_sig.py    # Angle-DTW re-ranking, handshape-codebook signals
├── pretrain_multi.py         # Encoder pretraining for T2 (public ASL data)
├── pretrain/                 # ASL ISLR pretraining script
├── make_kernel.py            # Packages runs as private Kaggle notebooks
├── autopilot.py              # Run automation
├── validate_sub.py           # Pre-upload submission checks
├── *_cv.py                   # Validation experiments, one per idea
├── proxy_*.py, audit_*.py    # Label-free test-shift audits
├── runs/*.sh                 # Training and build scripts for each submission
└── docs/                     # Final pitch deck (PDF)
```

## Getting Started

**Requirements:**
- Python 3.12
- PyTorch, NumPy, pandas, SciPy
- Runs on CUDA, Apple MPS or CPU

```bash
# Point to the competition data (not included); metric.py must be in that folder
export NSL_DATA=/path/to/final-public
export NSL_WORK=$PWD/work

# Cross-validate one variant
python nsl.py cv --epochs 200 --seed 0 --arch convtf --strong-aug --angles --shift-aug

# Train on all data and write a submission
python nsl.py full --epochs 200 --seeds 3 --arch convtf --strong-aug --angles --shift-aug \
                   --tau 1 --gamma 1 --t2-mode knn

# Ensemble saved models with DTW re-ranking
python ens.py --models runs/*/model_seed0.pt --t2-mode knn --dtw 1 --out work/submission.csv
```

The exact model lists and environment flags for each submission are in `runs/`. The scripts contain absolute paths from our own machines; adjust them to yours.

## External Data

The only external resource is the public **Google Isolated Sign Language Recognition** dataset (Kaggle `asl-signs`). We used it only to pretrain the recognition (T2) encoder. Translation (T1) models are trained from scratch on NSL data.

## Team

| Member | Role | Finalist ID |
|---|---|---|
| **Siddanta Sodari** | Team leader: training, research, approach selection | AIDA-2026-0029 |
| **Rajib Sedai** | Training runs, shift experiments, evaluation review | AIDA-2026-0030 |

Birendra Multiple Campus

## Development History

The commit history follows the competition timeline:
- **Semifinal:** pipeline and ASL pretraining.
- **Final round:** five encoder variants, then the test-shift analysis.
- **The repairs:** pose-free models, the shoulder, depth, turn and jitter fixes, and the final ensemble.

We assembled the history on 19 December 2026 from our timestamped working files and versioned backups of `nsl.py` and `ens.py`. Each commit contains the code as it stood at its date.

## Status

This is the code as submitted for the AiDA 2.0 Final on 19 December 2026. We plan to clean it up and document it further.
