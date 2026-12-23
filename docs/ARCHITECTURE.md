# How the system works

This page walks through the pipeline from raw landmark files to a submission, and points at the code for each step. Read it before changing anything in `src/`.

```
 .npz landmark clips ─► prep (normalise, cache) ─► features (622/frame) ─► encoder (5 variants)
                                                                              │
                                    ┌─────────────────────────────────────────┴───────────────┐
                                    ▼                                                         ▼
                         Task 2: sign embedding                                   Task 1: word logits
                 kNN over training gallery (per model)                     averaged over models
                 + joint-angle DTW re-rank (dtw_t2.py)                     MBR retrieval over the
                 + handshape codebook re-rank (hand_sig.py)                training phrase bank
                 + one-to-one assignment (Hungarian)                       (+ angle-DTW to phrase clips)
                                    │                                                         │
                                    └───────────────► submission.csv ◄────────────────────────┘
                                                      validate_sub.py
```

## 1. Input and preprocessing (`src/nsl.py`: `load_seq`, `cmd_prep`)

Each clip is a MediaPipe Holistic recording: `pose`, `left_hand`, `right_hand` and `face` arrays of 3D points per frame. No video is used.

- **Joint subset (77 joints):** 7 upper-body pose points (nose, shoulders, elbows, wrists), 21 + 21 hand points, and 28 face points (20 lip points, eye corners, brows). See `POSE`, `FACE`, `NJ`.
- **Normalisation:** coordinates are centred on the median shoulder midpoint and divided by the median shoulder width, so signers of any size and distance from the camera line up. Missing joints are zeroed and tracked in a mask.
- **Cache:** `python src/nsl.py prep` writes every normalised clip to `$NSL_WORK/cache.pt` so training does not re-read the raw files.

## 2. Features (`feats`, `resample`, `augment`)

Clips are resampled to a fixed length (`L_T2 = 64` frames for isolated signs, `L_T1 = 160` for phrases), using detected frames only. Per frame the model sees:

- joint positions and velocities (velocity only where the joint is detected in both frames, so detection drop-outs don't create spikes);
- wrist-relative, scale-normalised hand shapes for each hand;
- with `--angles`, the cosine of the bend at every finger joint (15 per hand), which does not depend on hand size;
- four presence flags (pose, left hand, right hand, face).

Training augmentation (`augment`, `--strong-aug`, `--aug2`, `--shift-aug`, `NSL_YAWAUG`) covers speed changes, time and joint masking, rotation and shear, left-right mirroring, and simulated test-camera conditions (camera turn, shoulder shift).

## 3. Encoders (`Net` and the classes in `BACKBONES`)

One shared encoder produces a 256-d clip embedding (attention pooling + LayerNorm). Five backbones were submitted, selected with `--arch`:

| Variant | `--arch` | Backbone | Class |
|---|---|---|---|
| A | `convtf` | 3 Conv1D blocks + 2-layer Transformer | `Net` / `ConvBlock` |
| B | `stgcn` | Spatio-temporal graph conv over the 77-joint skeleton | `STGCN` |
| C | `gru` | Bidirectional GRU | `BiGRU` |
| D | `tcn` | Dilated temporal conv net | `TCN` |
| E | `conformer` | Conformer blocks | `Conformer` |

`src/models/architectures.py` re-exports them for readers who want the models without the rest of `nsl.py`.

Two heads sit on the embedding:

- **sign head** over the isolated-sign labels: linear, or CosFace with margin (`--cos`);
- **word head**: a bag-of-words over the phrase vocabulary, trained on Task 1 clips (`--t1w` sets its weight).

Optional extras: a gradient-reversal signer adversary (`--adv`), a supervised contrastive loss (`NSL_NCE`), and ASL pretraining of the encoder for Task 2 only (`--init`, from `src/training/islr_pretrain_xs.py`).

Training (`train_model`): AdamW (lr 1e-3, weight decay 0.05), one-cycle schedule, batches of 64 Task 2 clips plus 32 Task 1 clips, label smoothing 0.1. Seeds are fixed: `torch.manual_seed(seed)` and `np.random.default_rng(seed)`.

## 4. Task 2 inference: one-shot recognition (`src/ens.py`, `src/dtw_t2.py`, `src/hand_sig.py`)

Many signs have very few training clips, so recognition is treated as retrieval rather than plain classification:

1. **kNN per model.** Each model embeds the test query and every training (gallery) clip; similarity is centred cosine. Class score = best-matching gallery clip of that class. Scores are averaged across the ensemble, each model in its own embedding space.
2. **Joint-angle DTW re-rank** (`dtw_t2.py`). Dynamic time warping over finger-bend and elbow angle sequences (optionally palm normals and finger spread), z-scored and fused with the embedding similarity. Training-free.
3. **Handshape codebook re-rank** (`hand_sig.py`, `NSL_HANDSIG`). Hand-curve paths and PCA-codeword histograms compared with Jaccard similarity.
4. **Assignment.** A one-to-one (Hungarian) step spreads predictions over labels when that helps the macro metric (`--t2-mode knn+assign`).

## 5. Task 1 inference: phrase translation (`mbr_decode`, `ens.py`)

The word head gives a score per vocabulary word. Rather than generating free text, the system retrieves the best phrase from the bank of training phrases with **minimum Bayes risk (MBR)** decoding: each candidate's expected utility is computed with the competition's own metric mix (BLEU, ROUGE-L, chrF++), with length normalisation (`--gamma`). Angle-DTW to training phrase clips can be added (`--t1-dtw`).

## 6. Label-free test-time repairs

Audits of the Final test set (see `experiments/audit_*` and `experiments/proxy_*`) found the test recordings differ from training in measurable ways. Each fix is switched on with an environment variable and touches test clips only:

| Problem found | Fix | Flag |
|---|---|---|
| Test hand/face depth stored in a different convention | move test z into the training convention | `NSL_ZFIX=1` |
| Test cameras turned 24–37° | frontalise the clip | `NSL_DEYAW=1` (`NSL_DTW_DEYAW=1` for DTW queries) |
| Test pose shoulders misplaced | re-anchor shoulders on the face | `NSL_SHREPAIR=1` |
| Unreliable test pose points | drop the pose points altogether | `NSL_NOPOSE=1` |
| Extra frame-to-frame jitter | temporal Gaussian smoothing | `NSL_SMOOTH=<sigma>` |

They were checked without test labels, by measuring whether repaired test embeddings sit closer to the training data, and with labels on cross-validation hold-outs corrupted the same way.

## 7. Ensembling and the final picks

`src/ens.py` loads any set of saved models (`--models`, `--t2-only-models`, `--t1-only-models`) and combines them as above. The recipes for the two selected submissions (X36c and X28) live in `scripts/runs/` and are explained in [REPRODUCING.md](REPRODUCING.md). The full reasoning, results and ablations are in the technical report, `docs/BOSC_AiDA2026_Final_Report.pdf`.
