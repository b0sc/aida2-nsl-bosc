"""The five architecture variants (Team BOSC, AiDA 2.0 NSL Final).

All share features, heads (sign head + 697-word head), training and decoding; only the temporal encoder differs.
Select with --arch (see configs/variant_*.yaml):
  A  convtf     Conv1D (depthwise) + 2-layer Transformer      nsl.Net (default backbone, ConvBlock)
  B  stgcn      ST-GCN over the 77-joint skeleton              nsl.STGCN / nsl.GCNBlock
  C  gru        2-layer bidirectional GRU                      nsl.BiGRU
  D  tcn        dilated residual TCN                           nsl.TCN
  E  conformer  Conformer blocks (MHSA + conv module)          nsl.Conformer / nsl.ConformerBlock
CosFace sign head (used in the final ensembles): nsl.CosHead (--cos).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nsl import Net, ConvBlock, STGCN, GCNBlock, BiGRU, TCN, Conformer, ConformerBlock, CosHead  # noqa: F401

VARIANTS = {"A": "convtf", "B": "stgcn", "C": "gru", "D": "tcn", "E": "conformer"}
