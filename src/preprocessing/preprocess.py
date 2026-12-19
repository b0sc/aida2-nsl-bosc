"""Preprocessing entry point (Team BOSC, AiDA 2.0 NSL Final).

The implementation lives in src/nsl.py:
  - joint subset (77 joints), shoulder normalisation, detected-only resampling: nsl.load_clip / nsl.prep
  - 622 per-frame features (positions, masked velocities, wrist-relative hands, finger angles)
  - label-free test repairs: NSL_ZFIX (depth convention), NSL_SMOOTH (jitter), NSL_DEYAW (camera turn),
    NSL_SHREPAIR (face-anchored shoulders), NSL_NOPOSE (drop misregistered pose points)
Usage:  PYTHONPATH=src python src/preprocessing/preprocess.py   (== python src/nsl.py prep)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import runpy
NSL = os.path.join(os.path.dirname(__file__), "..", "nsl.py")

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "prep", *sys.argv[1:]]
    runpy.run_path(NSL, run_name="__main__")
