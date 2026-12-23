# Data: what the code expects (and what this repo does not contain)

**No competition data is in this repository**, now or in its history: no landmark files, no training or test tables, no labels or phrases, and not the official `metric.py`. The AiDA 2.0 NSL data was provided under an NDA. To run the code you need your own authorised copy, for example by joining a future edition of the challenge, or a dataset you have recorded in the same format.

Every script prints aggregate numbers only (counts, shapes, scores), never rows, labels or phrases. Please keep it that way in anything you add (see [CONTRIBUTING.md](../CONTRIBUTING.md)).

## Folder layout

Point `NSL_DATA` at a folder that looks like this:

```
$NSL_DATA/
├── train_t1.csv                         Task 1 (translation) training clips
├── train_t2.csv                         Task 2 (recognition) training clips
├── test.csv                             test clips of both tasks
├── sign_to_prediction_index_map.json    {sign label: index} for Task 2
├── metric.py                            the official scorer (imported by nsl.py at start-up)
└── <clip files>.npz                     one file per clip, at the relative path given in the CSVs
```

`NSL_WORK` (default `src/work/`) is where the cache, trained weights (`model_seed*.pt`), CV dumps and submissions are written.

## Tables

The code reads these columns:

| File | Columns used |
|---|---|
| `train_t1.csv` | `sequence_id`, `path`, `participant_id`, `phrase` (Devanagari text) |
| `train_t2.csv` | `sequence_id`, `path`, `participant_id`, `sign` |
| `test.csv` | `sequence_id`, `path`, `participant_id`, `task_type` (`translation` or `recognition`) |

## Clip files (`.npz`)

Each clip is a NumPy archive with one array per MediaPipe Holistic landmark group, shaped `(frames, points, coords)`:

| Key | Points | Notes |
|---|---|---|
| `pose` | 33 | only the first 3 coordinates (x, y, z) are used |
| `left_hand` | 21 | |
| `right_hand` | 21 | |
| `face` | 468+ | 28 of them are used (lips, eye corners, brows) |

A frame where a group was not detected is all zeros; the code treats it as missing. Coordinates are MediaPipe's image-normalised x, y and relative z.

## Submission format

`src/validate_sub.py` checks a submission against `test.csv`:

- columns exactly `sequence_id, task_type, prediction`;
- one row per test `sequence_id`, with `task_type` copied from `test.csv`;
- recognition rows: a label from `sign_to_prediction_index_map.json`;
- translation rows: non-empty Devanagari text without trailing sentence punctuation.

The two selected submissions are in `submission/` (full file plus one file per task). They are the team's own predictions; they contain no ground truth.

## External data

The only external data is the public [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) dataset (ASL), used only to pretrain the Task 2 encoder (`src/training/islr_pretrain_xs.py`, `src/training/pretrain_multi.py`). Task 1 models are trained from scratch on NSL data.
