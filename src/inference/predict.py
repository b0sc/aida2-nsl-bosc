"""Inference entry point (Team BOSC, AiDA 2.0 NSL Final). Wraps src/ens.py.

Ensembles saved models: T2 = centred cosine kNN per model, averaged, re-ranked by joint-angle DTW (src/dtw_t2.py,
handshape codebook src/hand_sig.py); T1 = averaged word logits -> MBR phrase retrieval. Then validate with
src/validate_sub.py. The exact commands for the two selected submissions are in README.md.
"""
import os, runpy, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

if __name__ == "__main__":
    runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "ens.py"), run_name="__main__")
