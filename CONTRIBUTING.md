# Contributing

This repository is a finished competition entry and a starting point for future BOSC sign-language work. Improvements, ports and follow-up research are welcome.

## Ground rules

1. **Never commit competition data.** No `.npz` clips, no `train_*.csv` / `test.csv`, no `metric.py`, no labels or phrases, no landmark caches (`work/cache.pt`), no notebook outputs that show rows. `.gitignore` blocks the common cases; check `git status` before every commit anyway.
2. **Print aggregates only.** Scripts may print counts, shapes and scores, never individual rows, sign labels, phrases, participant ids or sequence ids. Follow the pattern in `src/nsl.py`.
3. **No credentials.** Kaggle tokens and API keys stay in your environment (`~/.kaggle/kaggle.json`), never in code or scripts.
4. **Keep old results reproducible.** New behaviour goes behind a flag or an environment variable whose default leaves existing commands byte-identical. That is why so many `NSL_*` switches exist (listed in [docs/REPRODUCING.md](docs/REPRODUCING.md)).

## Where things go

| You are adding | Put it in |
|---|---|
| a new encoder | a class in `src/nsl.py`, registered in `BACKBONES`, re-exported in `src/models/architectures.py`, plus a `configs/variant_*.yaml` |
| a feature or augmentation | `feats` / `augment` in `src/nsl.py`, behind a CLI flag stored in `ABL` or `CFG` |
| a test-time repair | a `*_repair` function in `src/nsl.py`, called from `setup()` behind an `NSL_*` variable |
| an inference or ensembling idea | `src/ens.py` (Task 2 re-rankers in their own module like `dtw_t2.py`) |
| a one-off study | `experiments/<topic>_cv.py` with a one-line docstring saying what it tests, and a row in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| a run recipe | `scripts/runs/` |

## Workflow

1. Fork the repository and create a branch.
2. Make your change; run `python src/nsl.py cv ...` on your data and report the aggregate score before and after.
3. Run `python src/validate_sub.py <submission.csv>` if you produce submissions.
4. Update the docs that describe what you changed.
5. Open a pull request describing the change, the command you ran and the result.

## Ideas for future work

- Port the pipeline to a live demo: MediaPipe in the browser plus an exported encoder (ONNX) for real-time NSL recognition.
- Record a small, openly licensed NSL landmark dataset so the code can be run end to end without NDA data.
- Replace phrase retrieval with a sequence decoder once more translation data is available.
- Package `nsl.py` into smaller modules (data, features, models, train, decode) with unit tests.

Questions: open an issue, or reach BOSC through [bosc.org.np](https://bosc.org.np).
