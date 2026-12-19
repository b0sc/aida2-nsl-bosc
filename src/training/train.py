"""Training entry point (Team BOSC, AiDA 2.0 NSL Final). Wraps `python src/nsl.py full|cv`.

Seeds are fixed in code (nsl.train_model: torch.manual_seed(seed), numpy default_rng(seed)); --seeds N trains seeds 0..N-1
(NSL_SEED_OFF shifts the range, as used for the extra ensemble members).
Example (Variant A):  PYTHONPATH=src python src/training/train.py full --epochs 200 --seeds 3 --arch convtf \
                          --strong-aug --angles --shift-aug --tau 1 --gamma 1 --t2-mode knn
ASL pretraining for the T2 encoder (public Google ISLR `asl-signs`, run on Kaggle): islr_pretrain_xs.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import runpy
NSL = os.path.join(os.path.dirname(__file__), "..", "nsl.py")

if __name__ == "__main__":
    runpy.run_path(NSL, run_name="__main__")
