# Experiments index

`experiments/` holds the validation and ablation scripts behind the report. They were written fast during the Final round (most are dated 17–19 December 2026 in their docstring), so treat them as a lab notebook: each answers one question and prints aggregate numbers. Most read the CV dumps that `python src/nsl.py cv --dump` writes to `$NSL_WORK` (`oof*.npz`) instead of retraining.

Run them from the repository root with `src/` on the path:

```bash
export PYTHONPATH=$PWD/src NSL_DATA=/path/to/data NSL_WORK=$PWD/work
python experiments/<script>.py
```

Each script's first docstring line says what it tests. The families:

| Prefix | Question it answers |
|---|---|
| `audit_a_*`, `audit_b_*`, `audit_m.py`, `frame_audit.py`, `coord_range.py`, `aspect_*`, `anchor_check.py`, `signer_shift.py`, `yaw_signer.py`, `pca_shift.py` | **How does the test set differ from training?** Label-free, aggregate statistics: depth convention, camera turn, shoulder misplacement, jitter, framing, duplicated hands, per-signer geometry. These findings motivated the test-time repairs. |
| `proxy*.py` | **Does a repair move test clips closer to the training data?** Label-free checks of each fix on the real test clips (nearest-neighbour similarity, DTW distance). |
| `smooth_cv.py`, `yawdtw_cv.py`, `shcv_eval.py`, `fixcv.py` | **Does a repair help when we know the answer?** The same corruption applied to labelled CV hold-outs, scored with the official metric. |
| `dtw_*.py`, `infer_cv*.py`, `hubcv.py`, `linalg_cv.py`, `pairnap_cv.py`, `meanang_cv.py`, `coscheck.py`, `bench_t2.py` | **Task 2 inference choices:** DTW features and weights, hubness correction, nuisance-subspace removal, CosFace vs. softmax heads. |
| `handsig_*.py`, `rotsoft_cv.py`, `curve_ablation_cv.py` | **Handshape codebook re-ranking** (`src/hand_sig.py`) and its settings. |
| `signer_cv.py`, `dropsig_cv.py`, `mine_t1.py` | **Data-level ideas:** using signer identity, dropping minority signers, mining extra gallery clips from phrase clips. |
| `t1*.py`, `spot_cv.py`, `bleuhedge.py`, `guess_cv.py` | **Task 1 decoding:** MBR utility and candidate pool, DTW to phrase clips, sign spotting, metric-aware hedging, constant baselines. |
| `x28_cv.py`, `x29_cv.py`, `final3_cv.py`, `cand_cv.py`, `est.py`, `seeds_cv.py`, `yaw*_cv.py`, `blend_cv.py`, `ext_cv.py`, `vote_*.py`, `abstain_cv.py` | **Choosing the final submissions:** local scores of each candidate recipe under all measured test effects, value of extra seeds, ensemble weights, voting. |
| `viz_*.py`, `handsig_plot.py` | Figures for the internal data-visualisation PDF (no labels or ids). |
| `mk_combo.py`, `loc_patch.py`, `audit_b_agg.py`, `audit_b_counts.py` | Small helpers used by the scripts above. |

The result of each study, and which ones made it into the final recipe, is written up in `docs/BOSC_AiDA2026_Final_Report.pdf` and the findings deck `docs/TeamBOSC_AiDA2026_NSL_Final.pdf`.
