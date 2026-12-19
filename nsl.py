"""Team BOSC: AiDA 2026 NSL semifinal pipeline (runs on the Mac, MPS).

Subcommands
  prep                         normalise landmarks and cache them
  cv   --epochs E --seed S     T2 hold-out + 5-fold T1 CV, scored with official metric.py
  full --epochs E --seeds N    train on all data, write submission.csv

Prints aggregate numbers only (NDA): counts, shapes, scores. Never rows, labels or phrases.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NSL_DATA", ROOT / "data"))
WORK = Path(os.environ.get("NSL_WORK", ROOT / "work"))
WORK.mkdir(exist_ok=True)
DEV = torch.device(os.environ.get("NSL_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("metric", DATA / "metric.py")
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)

# ── joints: 7 upper-body pose, 21+21 hands, 28 face (lips, eye corners, brows) ──
POSE = [0, 11, 12, 13, 14, 15, 16]
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
FACE = LIPS + [33, 133, 362, 263] + [70, 105, 300, 334]
LH, RH = slice(7, 28), slice(28, 49)
NJ = 7 + 21 + 21 + len(FACE)  # 77
L_T2, L_T1 = 64, 160
ABL = {"raw_velocity": False, "v1_resample": False, "mirror": False, "tta": False, "strong_aug": False, "t1_nocrop": False, "no_face": False, "aug2": False, "angles": False, "shift_aug": False, "trim": os.environ.get("NSL_TRIM") == "1"}  # single-factor ablations (D5, D7); D22 mirror/TTA
# left-right mirror permutation of the 77 joints (MediaPipe symmetric pairs; hands swap blocks)
_FACE_PAIRS = {61: 291, 185: 409, 40: 270, 39: 269, 37: 267, 0: 0, 375: 146, 321: 91, 405: 181, 314: 84, 17: 17,
               33: 263, 133: 362, 70: 300, 105: 334}
_FACE_PAIRS |= {v: k for k, v in _FACE_PAIRS.items()}
MIRROR = np.array([0, 2, 1, 4, 3, 6, 5] + list(range(28, 49)) + list(range(7, 28))
                  + [49 + FACE.index(_FACE_PAIRS[j]) for j in FACE])
CFG = {"prefetch": False, "amp": False, "init": None, "ls": 0.1, "t1w": 3.0, "adv": 0.0, "n_pid": 0, "cos": False, "cos_s": 30.0, "cos_m": 0.2, "arch": "convtf"}  # cos: D24 CosFace sign head  # optional pretrained encoder (Option B, cmd_pretrain)


def load_tables():
    t1 = pd.read_csv(DATA / "train_t1.csv")
    t2 = pd.read_csv(DATA / "train_t2.csv")
    test = pd.read_csv(DATA / "test.csv")
    labels = json.loads((DATA / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    t1["phrase"] = t1.phrase.map(clean)
    if os.environ.get("NSL_DROPSIG") == "1":  # 19 Dec (approach 3): drop minority signers' TRAINING clips (T2 < MIN2 clips, T1 < MIN1 clips)
        m2, m1 = int(os.environ.get("NSL_DROPSIG_MIN2", "50")), int(os.environ.get("NSL_DROPSIG_MIN1", "5"))
        c2, c1 = t2.participant_id.value_counts(), t1.participant_id.value_counts()
        t2 = t2[t2.participant_id.map(c2) >= m2].reset_index(drop=True)
        t1 = t1[t1.participant_id.map(c1) >= m1].reset_index(drop=True)
        print(f"NSL_DROPSIG: kept T2 {len(t2)} clips / {t2.sign.nunique()} classes, T1 {len(t1)} clips", flush=True)
    return t1, t2, test, labels


def clean(s):
    s = metric._normalize_text(str(s))
    while s and s[-1] in "।.?!,|":
        s = s[:-1].rstrip()
    return s


# ── preprocessing ────────────────────────────────────────────────────────────
def load_seq(path, zfix=0.0):
    """zfix (19 Dec): TEST files store absolute hand/face z; training has hand z relative to the wrist and face z centred per frame.
    zfix=1 moves test z into the training convention (training clips unchanged); -1 = wrong-way control (doubles the offset)."""
    with np.load(DATA / path, allow_pickle=False) as a:
        pose, lh, rh, face = a["pose"][..., :3], a["left_hand"], a["right_hand"], a["face"]
    if zfix:
        lh, rh, face = lh.copy(), rh.copy(), face.copy()
        for h in (lh, rh):
            pr = np.abs(h).sum((1, 2)) > 0
            h[pr, :, 2] -= zfix * h[pr, :1, 2]
        pr = np.abs(face).sum((1, 2)) > 0
        face[pr, :, 2] -= zfix * face[pr, :, 2].mean(1, keepdims=True)
    T = pose.shape[0]
    pm, lm, rm, fm = [np.abs(x).sum((1, 2)) > 0 for x in (pose, lh, rh, face)]
    xyz = np.concatenate([pose[:, POSE], lh, rh, face[:, FACE]], 1).astype(np.float32)
    mask = np.zeros((T, NJ), bool)
    mask[:, :7] = pm[:, None]
    mask[:, LH] = lm[:, None]
    mask[:, RH] = rm[:, None]
    mask[:, 49:] = fm[:, None]
    if pm.any():
        sh = pose[pm][:, [11, 12]]
        center = np.median((sh[:, 0] + sh[:, 1]) / 2, 0)
        width = float(np.median(np.linalg.norm(sh[:, 0, :2] - sh[:, 1, :2], axis=-1)))
    else:
        center, width = np.zeros(3, np.float32), 0.3
    xyz = (xyz - center) / max(width, 1e-3)
    xyz[~mask] = 0
    return np.clip(xyz, -10, 10).astype(np.float16), mask


def cmd_prep(_):
    t1, t2, test, _ = load_tables()
    cache = {}
    for df in (t1, t2, test):
        for sid, path in zip(df.sequence_id, df.path):
            cache[int(sid)] = load_seq(path)
    torch.save(cache, WORK / "cache.pt")
    print(f"cached {len(cache)} sequences, joints {NJ}")


# ── augmentation and features ────────────────────────────────────────────────
def mirror(xyz, m):
    """Left-right mirror: negate x (shoulder-centred) and swap symmetric joints (D22)."""
    xyz = xyz[:, MIRROR].astype(np.float32)
    xyz[..., 0] *= -1
    return xyz, m[:, MIRROR]


YAWAUG = float(os.environ.get("NSL_YAWAUG", "0"))  # 19 Dec: train-time camera-yaw augmentation, max |deg| (test cameras turned 24-37 deg)


def yaw_view(xyz, m, d):
    """19 Dec: simulate a camera turned by d deg about the vertical axis after shoulder-width normalisation (inverse of
    deyaw_repair): local hand shapes and the face rotate by d, global y/z offsets about the face centre inflate by 1/cos(d)."""
    fm = m[:, 49:77].all(1)
    if fm.sum() < 1:
        return xyz
    r = np.radians(-d); cs = np.cos(r)
    R = np.array([[np.cos(r), 0, -np.sin(r)], [0, 1, 0], [np.sin(r), 0, np.cos(r)]], np.float32)
    x = xyz.astype(np.float32).copy(); c = x[:, 49:77].mean(1); c[~fm] = np.median(c[fm], 0)
    g = np.array([1, 1 / cs, 1 / cs], np.float32)
    x[:, 49:77] = c[:, None] + ((x[:, 49:77] - c[:, None]) / cs) @ R.T
    for off in (7, 28):
        w = x[:, off:off + 1].copy()
        x[:, off:off + 21] = c[:, None] + (w - c[:, None]) * g + ((x[:, off:off + 21] - w) / cs) @ R.T
    x[:, :7] = c[:, None] + (x[:, :7] - c[:, None]) * g
    x[~m] = 0
    return x


def augment(xyz, m, rng, keep_all=False):
    """keep_all (D30): no temporal crop / time mask, so every signed word stays in a T1 clip."""
    xyz = xyz.astype(np.float32).copy()
    m = m.copy()
    if ABL["mirror"] and rng.random() < 0.5:
        xyz, m = mirror(xyz, m)
    if ABL["shift_aug"] and rng.random() < 0.5:  # Final: test-condition augmentation
        xyz, m = (cam_shift if CAMAUG else test_shift)(xyz, m, rng, rng.uniform(0.5, 1.5))
    if ABL["strong_aug"] and len(xyz) > 4:  # D26 (ISLR-2023 style): random speed 0.7-1.3x
        T0 = len(xyz)
        lo, hi = (0.5, 1.5) if ABL["aug2"] else (0.7, 1.3)  # D33: wider speed range
        idx = np.rint(np.linspace(0, T0 - 1, max(4, int(T0 * rng.uniform(lo, hi))))).astype(int)
        xyz, m = xyz[idx], m[idx]
    if YAWAUG > 0 and rng.random() < 0.5:  # 19 Dec
        xyz = yaw_view(xyz, m, rng.uniform(-YAWAUG, YAWAUG))
    T = len(xyz)
    if T > 8 and not keep_all:
        n = max(6, int(T * rng.uniform(0.8, 1.0)))
        s = int(rng.integers(0, T - n + 1))
        xyz, m = xyz[s:s + n], m[s:s + n]
    a = rng.uniform(-0.52, 0.52) if ABL["aug2"] else rng.uniform(-0.2, 0.2)  # D33: rotation +-30 deg
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    if ABL["aug2"]:  # D33: shear
        R = R @ np.array([[1, rng.uniform(-0.2, 0.2)], [rng.uniform(-0.2, 0.2), 1]], np.float32)
    sc = rng.uniform(0.85, 1.15) * np.array([1, rng.uniform(0.92, 1.08)], np.float32)
    xyz[..., :2] = (xyz[..., :2] @ R.T) * sc + rng.uniform(-0.1, 0.1, 2).astype(np.float32)
    xyz += rng.normal(0, 0.01, xyz.shape).astype(np.float32)
    for sl in (LH, RH):
        if rng.random() < 0.1:
            m[:, sl] = False
    if ABL["strong_aug"]:  # D26: time masking (one span, 5-20%) and joint masking (5-15% of joints)
        T1_ = len(m)
        if rng.random() < 0.5 and T1_ > 8 and not keep_all:
            L = max(1, int(T1_ * rng.uniform(0.05, 0.2)))
            s0 = int(rng.integers(0, T1_ - L + 1))
            m[s0:s0 + L] = False
        if rng.random() < 0.5:
            m[:, rng.random(NJ) < rng.uniform(0.05, 0.15)] = False
    if ABL["aug2"]:
        T2_ = len(m)
        if T2_ > 8 and not keep_all:  # D33: up to 3 short time masks (each 2-8% of frames)
            for _ in range(int(rng.integers(0, 4))):
                L = max(1, int(T2_ * rng.uniform(0.02, 0.08)))
                s0 = int(rng.integers(0, T2_ - L + 1))
                m[s0:s0 + L] = False
        if rng.random() < 0.5:  # D33: finger dropout inside a time window (one hand, 1-2 fingers)
            hand = LH if rng.random() < 0.5 else RH
            fingers = rng.choice(5, size=int(rng.integers(1, 3)), replace=False)
            cols = [hand.start + 1 + 4 * f + j for f in fingers for j in range(4)]
            L = max(1, int(len(m) * rng.uniform(0.2, 0.6)))
            s0 = int(rng.integers(0, len(m) - L + 1))
            m[s0:s0 + L, cols] = False
    xyz[~m] = 0
    return xyz, m


MV = int(os.environ.get("NSL_MV", "0"))  # 19 Dec: cv --dump also saves multi-view embeddings (original + MV mild views, averaged)


def mild_view(xyz, m, rng):
    """19 Dec: a mild test-time view: speed 0.85-1.15x, crop to 90-100%, rotation +-6 deg, scale +-5%; no masking."""
    xyz = xyz.astype(np.float32).copy()
    T0 = len(xyz)
    if T0 > 4:
        idx = np.rint(np.linspace(0, T0 - 1, max(4, int(T0 * rng.uniform(0.85, 1.15))))).astype(int)
        xyz, m = xyz[idx], m[idx]
    T = len(xyz)
    if T > 8:
        n = max(6, int(T * rng.uniform(0.9, 1.0)))
        s0 = int(rng.integers(0, T - n + 1))
        xyz, m = xyz[s0:s0 + n], m[s0:s0 + n]
    a = rng.uniform(-0.1, 0.1)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    xyz[..., :2] = (xyz[..., :2] @ R.T) * rng.uniform(0.95, 1.05)
    xyz[~m] = 0
    return xyz, m


def predict_mv(model, cache, sids, L, n, seed):
    """19 Dec: L2-normalised mean of the original embedding and n mild views."""
    rng = np.random.default_rng(seed)
    acc = predict(model, cache, sids, L)[2]
    for _ in range(n):
        vc = {s_: mild_view(*cache[s_], rng) for s_ in sids}
        acc = acc + predict(model, vc, sids, L)[2]
    return acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8)


def test_shift(xyz, m, rng, strength=1.0):
    """Final round: imitate the measured test conditions (aggregate stats, Dec 12): left-hand detection ~45% of
    training's, camera tilted ~4.5 deg, signing ~1.2x slower. strength scales all three."""
    xyz = xyz.astype(np.float32).copy()
    m = m.copy()
    T0 = len(xyz)
    idx = np.rint(np.linspace(0, T0 - 1, max(4, int(T0 * (1 + 0.2 * strength))))).astype(int)
    xyz, m = xyz[idx], m[idx]
    a = math.radians(4.5 * strength) * (1 if rng.random() < 0.5 else -1)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    xyz[..., :2] = xyz[..., :2] @ R.T
    drop = rng.random(len(m)) < 0.55 * strength
    m[drop, LH] = False
    xyz[~m] = 0
    return xyz, m


def cam_shift(xyz, m, rng, strength=1.0):
    """Final v2 (17 Dec): imitate the MEASURED camera change for the same signers (aggregate, label-free stats):
    consistent shoulder-line roll -5..-10 deg (train ~+1), smaller apparent body, hands lower / further out (up to
    ~1 shoulder width), left hand detected ~45% as often, signing ~1.2x slower. Re-normalised on the shoulders after."""
    xyz = xyz.astype(np.float32).copy()
    m = m.copy()
    T0 = len(xyz)
    idx = np.rint(np.linspace(0, T0 - 1, max(4, int(T0 * (1 + 0.2 * strength))))).astype(int)
    xyz, m = xyz[idx], m[idx]
    a = math.radians(rng.uniform(-12, 2) * strength)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    xyz[..., :2] = xyz[..., :2] @ R.T
    dy, dx = rng.uniform(0.4, 1.3) * strength, rng.uniform(0.0, 0.7) * strength  # hands lower, further out
    for sl, sx in ((list(range(7, 28)) + [5], 1.0), (list(range(28, 49)) + [6], -1.0)):  # left hand+wrist: +x side in shoulder frame? use joint sign
        side = np.sign(np.median(xyz[:, sl[-1], 0][m[:, sl[-1]]])) if m[:, sl[-1]].any() else sx
        xyz[:, sl, 1] += dy
        xyz[:, sl, 0] += side * dx
    xyz[:, [3, 4], 1] += dy / 2  # elbows half way
    ok = m[:, 1] & m[:, 2]
    if ok.any():  # re-normalise on the rolled shoulders (centre and width), as load_seq does
        sh = xyz[ok][:, [1, 2]]
        c = np.median((sh[:, 0] + sh[:, 1]) / 2, 0)
        w = float(np.median(np.linalg.norm(sh[:, 0, :2] - sh[:, 1, :2], axis=-1)))
        xyz = (xyz - c) / max(w, 1e-3)
    drop = rng.random(len(m)) < 0.55 * strength
    m[drop, LH] = False
    xyz[~m] = 0
    return np.clip(xyz, -10, 10), m


SHIFT2 = os.environ.get("NSL_SHIFT2") == "1"  # shift-eval v2 = cam_shift instead of test_shift
CAMAUG = os.environ.get("NSL_CAMAUG") == "1"  # training aug v3 = cam_shift


NCE_W = float(os.environ.get("NSL_NCE", "0"))  # 19 Dec: weight of a supervised contrastive (SupCon/InfoNCE) loss on T2 embeddings, 2 augmented views
NCE_T = float(os.environ.get("NSL_NCE_T", "0.1"))  # its temperature
SHIFT3 = os.environ.get("NSL_SHIFT3") == "1"  # shift-eval v3 = pose_corrupt (the measured test corruption)


def pose_corrupt(xyz, m, rng, lh_drop=0.55):
    """17 Dec: imitate the measured Final-test landmark corruption (aggregate, label-free): pose wrists and nose
    displaced ~1.5-2.2 shoulder widths from the hand/face landmarks (T2 test median (+1.6,+0.9), T1 (-2.1,-0.2)),
    elbows partly (upper arm/forearm 1.2-2x training length); hands and face plausible. Plus slower signing and fewer
    left-hand detections (T2)."""
    xyz = xyz.astype(np.float32).copy()
    m = m.copy()
    T0 = len(xyz)
    idx = np.rint(np.linspace(0, T0 - 1, max(4, int(T0 * 1.2)))).astype(int)
    xyz, m = xyz[idx], m[idx]
    base = np.array([1.6, 0.9], np.float32) if rng.random() < 0.5 else np.array([-2.1, -0.2], np.float32)
    t = base * rng.uniform(0.7, 1.3) + rng.normal(0, 0.25, 2).astype(np.float32)
    xyz[:, [0, 5, 6], :2] += t
    xyz[:, [3, 4], :2] += t * rng.uniform(0.2, 0.7)
    drop = rng.random(len(m)) < lh_drop
    m[drop, LH] = False
    xyz[~m] = 0
    return np.clip(xyz, -10, 10), m


def eval_shift(xyz, m, rng):
    if SHIFT3:
        return pose_corrupt(xyz, m, rng)
    return cam_shift(xyz, m, rng) if SHIFT2 else test_shift(xyz, m, rng)


def query_variant(xyz, m, var):
    """raw | P1 (fix wrists+nose) | P2 (P1 + elbows masked)"""
    global FIX_ELBOW
    if var == "raw":
        return xyz, m
    keep, FIX_ELBOW = FIX_ELBOW, var == "P2"
    out = fix_pose(xyz, m)
    FIX_ELBOW = keep
    return out


def resample(xyz, m, L):
    """Linear interpolation that only mixes frames where the part was detected (D5 v2)."""
    T = len(xyz)
    pos = np.linspace(0, T - 1, L)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    a, b = xyz[i0].astype(np.float32), xyz[i1].astype(np.float32)
    m0, m1 = m[i0], m[i1]
    if ABL["v1_resample"]:  # v1: plain interpolation, nearest-frame mask
        out = a * (1 - w[..., None]) + b * w[..., None]
        mm = m[np.rint(pos).astype(int)]
        out[~mm] = 0
        return out, mm
    w = np.where(m0 & m1, w, np.where(m1, 1.0, 0.0)).astype(np.float32)  # one side missing: copy the other
    out = a * (1 - w[..., None]) + b * w[..., None]
    mm = m0 | m1
    out[~mm] = 0
    return out, mm


def feats(xyz, m):
    L = len(xyz)
    if ABL["no_face"]:  # D34: drop face/mouth points (one-shot studies found they hurt)
        xyz, m = xyz.copy(), m.copy()
        xyz[:, 49:], m[:, 49:] = 0, False
    # velocity only where the joint is detected in both frames (D7 v2: no detection spikes)
    both = m & np.vstack([m[:1], m[:-1]])
    vel = np.diff(xyz, axis=0, prepend=xyz[:1])
    if not ABL["raw_velocity"]:
        vel[~both] = 0
    parts = [xyz.reshape(L, -1), vel.reshape(L, -1)]
    for sl in (LH, RH):
        h = xyz[:, sl]
        rel = h - h[:, :1]
        scale = np.linalg.norm(rel[..., :2], axis=-1).max(1)[:, None, None] + 1e-4
        rel = rel / scale
        rel[~m[:, sl]] = 0
        parts.append(rel.reshape(L, -1))
    if ABL["angles"]:  # D35: cosine of the bend at each finger joint (15 per hand), invariant to signer size
        for sl in (LH, RH):
            h = xyz[:, sl]
            ang = []
            for f in range(5):
                chain = [0] + [1 + 4 * f + j for j in range(4)]
                for j in range(1, 4):
                    u, v = h[:, chain[j]] - h[:, chain[j - 1]], h[:, chain[j + 1]] - h[:, chain[j]]
                    ang.append((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6))
            ang = np.stack(ang, 1)
            ang[~m[:, sl].all(1)] = 0
            parts.append(ang)
    parts.append(np.stack([m[:, 0], m[:, 7], m[:, 28], m[:, 49]], 1).astype(np.float32))
    return np.concatenate(parts, 1).astype(np.float32)


DIN = NJ * 3 * 2 + 42 * 3 + 4


def make_batch(cache, sids, L, train, rng, flip=False):
    return torch.from_numpy(make_batch_np(cache, sids, L, train, rng, flip)).to(DEV)


def make_batch_np(cache, sids, L, train, rng, flip=False):
    xs = []
    for sid in sids:
        xyz, m = cache[sid]
        if flip:
            xyz, m = mirror(xyz, m)
        if train:
            xyz, m = augment(xyz, m, rng, keep_all=ABL["t1_nocrop"] and L == L_T1)
        xyz, m = resample(xyz, m, L)
        xs.append(feats(xyz, m))
    return np.stack(xs)


# ── model ────────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, d, k=7, p=0.2):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.pw = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, h):
        y = self.dw(self.ln(h).transpose(1, 2)).transpose(1, 2)
        return h + self.drop(F.gelu(self.pw(y)))


class CosHead(nn.Module):
    """D24: cosine classifier (CosFace, Wang+ 2018; 'Baseline++', Chen+ 2019): s * cos(e, w_c)."""
    def __init__(self, d, n):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, d) * 0.01)

    def forward(self, e):
        return CFG["cos_s"] * F.normalize(e, dim=-1) @ F.normalize(self.weight, dim=-1).T


class _GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g



# ── Final round: alternative backbones (one per submitted architecture) ──────
def _skeleton_adjacency():
    """77-node graph: 7 pose, 21+21 hands, 28 face; self loops; symmetric-normalised."""
    E = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (5, 7), (6, 28)]
    H = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    for off in (7, 28):
        E += [(off + a, off + b) for a, b in H]
    E += [(49 + i, 49 + (i + 1) % 20) for i in range(20)] + [(0, 49 + i) for i in range(20, 28)] + [(0, 49), (0, 59)]
    A = np.eye(NJ, dtype=np.float32)
    for a, b in E:
        A[a, b] = A[b, a] = 1
    d = A.sum(1) ** -0.5
    return torch.from_numpy(d[:, None] * A * d[None, :])


class GCNBlock(nn.Module):
    def __init__(self, cin, cout, A, k=9, p=0.2):
        super().__init__()
        self.register_buffer("A", A)
        self.B = nn.Parameter(torch.zeros_like(A))  # learned residual adjacency
        self.spatial = nn.Conv2d(cin, cout, 1)
        self.temporal = nn.Sequential(nn.BatchNorm2d(cout), nn.GELU(), nn.Conv2d(cout, cout, (k, 1), padding=(k // 2, 0), groups=cout),
                                      nn.Conv2d(cout, cout, 1), nn.BatchNorm2d(cout), nn.Dropout(p))
        self.res = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x):  # x (B, C, L, V)
        y = self.spatial(torch.einsum("bclv,vw->bclw", x, self.A + self.B))
        return F.gelu(self.temporal(y) + self.res(x))


class STGCN(nn.Module):
    """Spatial-temporal graph conv over the 77 joints (position, velocity, hand-relative shape per joint)."""
    def __init__(self, d):
        super().__init__()
        A = _skeleton_adjacency()
        ch = [9, 64, 96, 128, 128]
        self.bn = nn.BatchNorm1d(9 * NJ)
        self.blocks = nn.ModuleList([GCNBlock(ch[i], ch[i + 1], A) for i in range(4)])
        self.out = nn.Sequential(nn.Linear(128, d), nn.LayerNorm(d))

    def forward(self, x):  # x (B, L, DIN)
        B, L, _ = x.shape
        pos = x[..., :NJ * 3].reshape(B, L, NJ, 3)
        vel = x[..., NJ * 3:NJ * 6].reshape(B, L, NJ, 3)
        rel = torch.zeros_like(pos)
        rel[:, :, 7:49] = x[..., NJ * 6:NJ * 6 + 126].reshape(B, L, 42, 3)
        j = torch.cat([pos, vel, rel], -1)  # (B, L, V, 9)
        j = self.bn(j.reshape(B, L, -1).transpose(1, 2)).transpose(1, 2).reshape(B, L, NJ, 9)
        h = j.permute(0, 3, 1, 2)  # (B, 9, L, V)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h.mean(-1).transpose(1, 2))  # (B, L, d)


class BiGRU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(DIN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(self.rnn(self.inp(x))[0])


class TCN(nn.Module):
    """Pure temporal CNN: residual dilated convolutions, no attention or recurrence."""
    def __init__(self, d, dil=(1, 2, 4, 8, 1, 2, 4, 8), k=5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(DIN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.blocks = nn.ModuleList([nn.Conv1d(d, d, k, padding=k // 2 * r, dilation=r) for r in dil])
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in dil])
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        h = self.inp(x)
        for conv, ln in zip(self.blocks, self.lns):
            h = h + self.drop(F.gelu(conv(ln(h).transpose(1, 2)).transpose(1, 2)))
        return h


class ConformerBlock(nn.Module):
    def __init__(self, d, heads=4, k=15, p=0.2):
        super().__init__()
        ff = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(p), nn.Linear(2 * d, d), nn.Dropout(p))
        self.ff1, self.ff2 = ff(), ff()
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ln_conv = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ln_dw = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(p)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, h):
        h = h + 0.5 * self.ff1(h)
        a = self.ln_att(h)
        h = h + self.drop(self.att(a, a, a, need_weights=False)[0])
        c = F.glu(self.pw1(self.ln_conv(h)), -1)
        c = F.silu(self.ln_dw(self.dw(c.transpose(1, 2)).transpose(1, 2)))
        h = h + self.drop(self.pw2(c))
        return self.ln_out(h + 0.5 * self.ff2(h))


class Conformer(nn.Module):
    def __init__(self, d, n=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(DIN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.pos = nn.Parameter(torch.zeros(1, 256, d))
        self.blocks = nn.Sequential(*[ConformerBlock(d) for _ in range(n)])

    def forward(self, x):
        h = self.inp(x)
        return self.blocks(h + self.pos[:, :h.shape[1]])


BACKBONES = {"stgcn": STGCN, "gru": BiGRU, "tcn": TCN, "conformer": Conformer}

class Net(nn.Module):
    def __init__(self, n_sign, n_word, d=int(os.environ.get("NSL_D", 256))):
        super().__init__()
        self.backbone = BACKBONES[CFG["arch"]](d) if CFG["arch"] != "convtf" else None
        self.inp = nn.Sequential(nn.Linear(DIN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.convs = nn.Sequential(*[ConvBlock(d) for _ in range(3)])
        self.pos = nn.Parameter(torch.zeros(1, 256, d))
        layer = nn.TransformerEncoderLayer(d, 4, d * 2, 0.2, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        if self.backbone is not None:  # Final: the other backbones do not use the conv+transformer layers
            del self.inp, self.convs, self.pos, self.tf
        self.att = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)
        self.sign = CosHead(d, n_sign) if CFG["cos"] else nn.Linear(d, n_sign)
        self.word = nn.Linear(d, n_word)
        self.drop = nn.Dropout(0.3)
        if CFG["adv"] > 0:  # D31: signer classifier behind gradient reversal (Ganin & Lempitsky 2015)
            self.spk = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, CFG["n_pid"]))

    def embed(self, x):
        if self.backbone is not None:
            h = self.backbone(x)
        else:
            h = self.convs(self.inp(x))
            h = self.tf(h + self.pos[:, :h.shape[1]])
        w = torch.softmax(self.att(h), 1)
        return self.norm((w * h).sum(1))

    def forward(self, x):
        e = self.drop(self.embed(x))
        return self.sign(e), self.word(e)


# ── T1 text utilities: vocabulary, utility matrix, MBR ───────────────────────
def sent_bleu(p, r):
    p, r = metric._words(p), metric._words(r)
    if not p or not r:
        return 0.0
    logs = 0.0
    for n in range(1, 5):
        pc, rc = metric._ngrams(p, n), metric._ngrams(r, n)
        logs += math.log((sum((pc & rc).values()) + 1) / (sum(pc.values()) + 1))
    bp = 1.0 if len(p) > len(r) else math.exp(1 - len(r) / len(p))
    return bp * math.exp(logs / 4)


def utility(p, r):
    return 0.4 * sent_bleu(p, r) + 0.3 * metric._rouge_l(p, r) + 0.3 * metric._chrf_plus_plus(p, r)


def utility_matrix(bank):
    f = WORK / "utility.npy"
    meta = WORK / "utility.json"
    if f.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8")) == bank:
        return np.load(f)
    n = len(bank)
    U = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in range(n):
            U[i, j] = utility(bank[i], bank[j])
    np.save(f, U)
    meta.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    return U


def bank_word_matrix(bank, vocab_index):
    B = np.zeros((len(bank), len(vocab_index)), np.float32)
    for i, ph in enumerate(bank):
        for w in set(metric._words(ph)):
            if w in vocab_index:
                B[i, vocab_index[w]] = 1
    return B


def mbr_decode(word_logits, B, U, tau):
    """word_logits (N,V); B (C,V) word sets of candidates; U (C,C) utility[cand', cand]."""
    s = word_logits @ B.T  # log-likelihood up to a constant
    s = s / max(tau, 1e-6)
    s = s - s.max(1, keepdims=True)
    P = np.exp(s)
    P /= P.sum(1, keepdims=True)
    return (P @ U.T).argmax(1)  # expected utility of each candidate'


# ── training ─────────────────────────────────────────────────────────────────
def supcon_loss(z, y, t):
    """19 Dec: supervised contrastive loss (Khosla et al. 2020). z: (N, d) embeddings, y: (N,) labels; every anchor has >= 1 positive (its other view)."""
    z = F.normalize(z.float(), dim=-1)
    sim = z @ z.T / t
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -((logp * pos).sum(1) / pos.sum(1).clamp(min=1)).mean()


def train_model(cache, t2_items, t1_items, n_sign, vocab_index, epochs, seed, log=""):
    """t2_items: list of (sid, sign_idx); t1_items: list of (sid, phrase)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    V = len(vocab_index)
    model = Net(n_sign, V).to(DEV)
    if CFG["init"]:
        state = torch.load(CFG["init"], map_location="cpu")
        res = model.load_state_dict({k: v for k, v in state.items() if not k.startswith(("sign.", "word."))}, strict=False)
        if log.endswith(" 0") or log == "fold 0":  # D32: report once what --init actually loaded
            n_enc = sum(1 for k in model.state_dict() if not k.startswith(("sign.", "word.", "spk.")))
            print(f"  --init {CFG['init']}: loaded {len(state) - len(res.unexpected_keys)} tensors; encoder tensors missing "
                  f"{sum(1 for k in res.missing_keys if not k.startswith(('sign.', 'word.', 'spk.')))}/{n_enc}; unexpected {len(res.unexpected_keys)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    bs2, bs1 = 64, 32
    steps_per_epoch = math.ceil(len(t2_items) / bs2)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1)
    # word targets
    t1_bow = np.zeros((len(t1_items), V), np.float32)
    for i, (_, ph) in enumerate(t1_items):
        for w in set(metric._words(ph)):
            if w in vocab_index:
                t1_bow[i, vocab_index[w]] = 1
    t2_word = np.array([vocab_index.get(lbl, -1) for _, _, lbl in t2_items])
    t0 = time.time()

    def batches():
        """All randomness of training data, in the original order: identical stream with or without --prefetch."""
        t1_order = np.array([], int)
        for ep in range(epochs):
            perm = rng.permutation(len(t2_items))
            for k in range(steps_per_epoch):
                idx = perm[k * bs2:(k + 1) * bs2]
                x = make_batch_np(cache, [t2_items[i][0] for i in idx], L_T2, True, rng)
                if NCE_W > 0:
                    x = (x, make_batch_np(cache, [t2_items[i][0] for i in idx], L_T2, True, rng))
                j = x1 = None
                if t1_items:
                    if len(t1_order) < bs1:
                        t1_order = np.concatenate([t1_order, rng.permutation(len(t1_items))])
                    j, t1_order = t1_order[:bs1], t1_order[bs1:]
                    x1 = make_batch_np(cache, [t1_items[i][0] for i in j], L_T1, True, rng)
                yield ep, k, idx, x, j, x1

    stream = batches()
    if CFG["prefetch"]:  # D39: build the next batches on a CPU thread while the GPU trains
        import queue
        import threading
        q = queue.Queue(maxsize=3)

        def _producer():
            for item in batches():
                q.put(item)
            q.put(None)
        threading.Thread(target=_producer, daemon=True).start()
        stream = iter(q.get, None)
    use_amp = CFG["amp"] and DEV.type in ("cuda", "mps")
    scaler = torch.amp.GradScaler(DEV.type, enabled=use_amp and DEV.type == "cuda")
    model.train()
    for ep, k, idx, x, j, x1 in stream:
        if True:
            xb = None
            if NCE_W > 0:
                x, xb = x
                xb = torch.from_numpy(xb).to(DEV, non_blocking=True)
            x = torch.from_numpy(x).to(DEV, non_blocking=True)
            y = torch.tensor([t2_items[i][1] for i in idx], device=DEV)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=use_amp):
                if CFG["adv"] > 0:
                    e = model.drop(model.embed(x))
                    ls, lw = model.sign(e), model.word(e)
                    pid = torch.tensor([PID[t2_items[i][0]] for i in idx], device=DEV)
                    adv_loss = F.cross_entropy(model.spk(_GradRev.apply(e)).float(), pid)
                elif xb is not None:
                    assert CFG["adv"] == 0
                    e = model.embed(x)
                    ed = model.drop(e)
                    ls, lw = model.sign(ed), model.word(ed)
                    nce = supcon_loss(torch.cat([e, model.embed(xb)]), torch.cat([y, y]), NCE_T)
                else:
                    ls, lw = model(x)
                ls, lw = ls.float(), lw.float()
                if CFG["cos"]:  # additive cosine margin on the target class (CosFace)
                    ls = ls - CFG["cos_s"] * CFG["cos_m"] * F.one_hot(y, ls.shape[1])
                loss = F.cross_entropy(ls, y, label_smoothing=CFG["ls"])
                wt = torch.zeros(len(idx), V, device=DEV)
                for r, i in enumerate(idx):
                    if t2_word[i] >= 0:
                        wt[r, t2_word[i]] = 1
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(lw, wt)
                if CFG["adv"] > 0:
                    loss = loss + CFG["adv"] * adv_loss
                if xb is not None:
                    loss = loss + NCE_W * nce
                if x1 is not None:
                    _, lw1 = model(torch.from_numpy(x1).to(DEV, non_blocking=True))
                    loss = loss + F.binary_cross_entropy_with_logits(lw1.float(), torch.from_numpy(t1_bow[j]).to(DEV)) * CFG["t1w"]
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        if k == steps_per_epoch - 1 and ((ep + 1) % 20 == 0 or ep == epochs - 1):
            print(f"  {log} epoch {ep + 1}/{epochs} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, cache, sids, L, bs=64):
    sl, wl, em = [], [], []
    views = (False, True) if ABL["tta"] else (False,)
    for k in range(0, len(sids), bs):
        s_, w_, e_ = 0, 0, 0
        for flip in views:  # D22 TTA: average logits and normalised embeddings over original + mirror
            e = model.embed(make_batch(cache, sids[k:k + bs], L, False, None, flip))
            s_ = s_ + model.sign(e).float().cpu() / len(views)
            w_ = w_ + model.word(e).float().cpu() / len(views)
            e_ = e_ + F.normalize(e, dim=-1).float().cpu()
        sl.append(s_)
        wl.append(w_)
        em.append(F.normalize(e_, dim=-1))
    if not sids:
        return np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0))
    return torch.cat(sl).numpy(), torch.cat(wl).numpy(), torch.cat(em).numpy()


def softmax_np(z, t=1.0):
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def class_scores(sign_logits, em_q, em_tr, tr_lab, n_sign):
    """Per-class scores for the T2 decision modes (D17 v2).

    classifier: softmax of the sign head; knn: best cosine similarity per class on
    mean-centred, re-normalised embeddings [R46]; blend: average of the two.
    """
    mu = em_tr.mean(0, keepdims=True)
    q = em_q - mu
    t = em_tr - mu
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-8
    sim = q @ t.T
    K = np.full((len(q), n_sign), -1.0, np.float32)
    for j, lab in enumerate(tr_lab):
        np.maximum(K[:, lab], sim[:, j], out=K[:, lab])
    P = softmax_np(sign_logits)
    Kp = softmax_np(K, 0.05)
    return {"classifier": P, "knn": Kp, "blend": (P + Kp) / 2}


def decide(score, assign):
    """argmax, or a one-to-one assignment so no two clips share a label."""
    if not assign:
        return score.argmax(1)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-np.log(score + 1e-12))
    out = np.empty(len(score), int)
    out[r] = c
    return out


T2_MODES = [(m, a) for m in ("classifier", "knn", "blend") for a in (False, True)]


def mode_name(m, a):
    return m + ("+assign" if a else "")


def score_t2(pred_labels, true_labels):
    ids = list(range(len(true_labels)))
    sol = pd.DataFrame({"sequence_id": ids, "task_type": "recognition", "prediction": true_labels})
    sub = pd.DataFrame({"sequence_id": ids, "task_type": "recognition", "prediction": pred_labels})
    c = metric.compute_components(sol, sub, "sequence_id")
    return {k: round(c[k], 4) for k in ("t2_accuracy", "t2_macro_f1", "t2")}


def score_t1(pred, true):
    ids = list(range(len(true)))
    sol = pd.DataFrame({"sequence_id": ids, "task_type": "translation", "prediction": true})
    sub = pd.DataFrame({"sequence_id": ids, "task_type": "translation", "prediction": pred})
    c = metric.compute_components(sol, sub, "sequence_id")
    return {k: round(c[k], 4) for k in ("t1_bleu4", "t1_rouge_l", "t1_chrf++", "t1")}


def trim_idle(xyz, m, pad=2):
    """Final: cut the idle start and end of a sign clip (no detected hand raised above the resting elbow line).
    Test clips idle longer than training clips (active share 0.68 vs 0.76), which distorts fixed-length resampling."""
    hand = m[:, LH].any(1) | m[:, RH].any(1)
    wrist = np.minimum(np.where(m[:, 5], xyz[:, 5, 1], 9), np.where(m[:, 6], xyz[:, 6, 1], 9))
    on = np.where(hand & (wrist < np.median(np.maximum(xyz[:, 3, 1], xyz[:, 4, 1])) + 0.05))[0]
    if len(on) < 6:
        on = np.where(hand)[0]
    if len(on) < 6:
        return xyz, m
    a, b = max(0, on[0] - pad), on[-1] + pad + 1
    return xyz[a:b], m[a:b]


def trim_hand(xyz, m, pad=2, C=0.83447265625):
    """19 Dec: trim_idle using HAND-model wrists (7, 28) and an elbow line = shoulder line + C (C = median train offset,
    fixcv.py). Test pose wrists/elbows are misregistered, so trim_idle cuts test clips from wrong positions."""
    hand = m[:, LH].any(1) | m[:, RH].any(1)
    wrist = np.minimum(np.where(m[:, 7], xyz[:, 7, 1], 9), np.where(m[:, 28], xyz[:, 28, 1], 9))
    ok = m[:, 1] | m[:, 2]
    v = np.maximum(np.where(m[:, 1], xyz[:, 1, 1], -9), np.where(m[:, 2], xyz[:, 2, 1], -9))[ok]
    if not len(v):
        return xyz, m
    on = np.where(hand & (wrist < np.median(v) + C + 0.05))[0]
    if len(on) < 6:
        on = np.where(hand)[0]
    if len(on) < 6:
        return xyz, m
    a, b = max(0, on[0] - pad), on[-1] + pad + 1
    return xyz[a:b], m[a:b]


def pose_offset(xyz, m):
    """17 Dec: median (hand wrist - pose wrist) over frames where both are detected, both hands; None if too few."""
    d = []
    for pj, hj in ((6, 28), (5, 7)):
        ok = m[:, pj] & m[:, hj]
        if ok.any():
            d.append(xyz[ok, hj, :2].astype(np.float32) - xyz[ok, pj, :2].astype(np.float32))
    d = np.concatenate(d) if d else np.zeros((0, 2), np.float32)
    return np.median(d, 0) if len(d) >= 3 else None


FIX_ELBOW = os.environ.get("NSL_POSEFIX_ELBOW") == "1"
NOSE_FROM_LIPS = np.array([0.011, -0.107], np.float32)  # training median of pose nose - lip-ring centre (shoulder units), set in setup()


def fix_pose(xyz, m, thr=0.25):
    """17 Dec: in the Final TEST clips the pose WRISTS and NOSE sit ~1.5-2 shoulder widths away from the hand-model
    wrists and the face (training: pose wrist = hand wrist within ~0.03), while shoulders, elbows, hands and face are
    plausible. Replace the pose wrists with the hand wrists (missing where the hand is missing) and the pose nose with
    lip-ring centre + training offset. Label-free, per clip; clips with offset below thr are untouched."""
    t = pose_offset(xyz, m)
    if t is None or np.linalg.norm(t) < thr:
        return xyz, m
    x = xyz.astype(np.float32).copy()
    m = m.copy()
    for pj, hj in ((6, 28), (5, 7)):
        x[:, pj] = x[:, hj]
        m[:, pj] = m[:, hj]
    lips = list(range(49, 69))
    okf = m[:, 49]
    x[:, 0] = 0
    x[okf, 0, :2] = x[okf][:, lips, :2].mean(1) + NOSE_FROM_LIPS
    x[okf, 0, 2] = x[okf][:, lips, 2].mean(1)
    m[:, 0] = okf
    if FIX_ELBOW:
        m[:, [3, 4]] = False  # elbows are also displaced in many test clips (forearm 1.4-2x training length)
    x[~m] = 0
    return x.astype(xyz.dtype), m


def mask_pose(cache):
    """18 Dec: copy of a cache with pose nose, elbows and wrists marked missing (NSL_NOPOSE models)."""
    out = {}
    for k, (x, mm) in cache.items():
        x, mm = x.copy(), mm.copy()
        mm[:, [0, 3, 4, 5, 6]] = False
        x[~mm] = 0
        out[k] = (x, mm)
    return out


def _face_shoulder_offset(x, m):
    """19 Dec: per-clip median (face-mesh centre - pose shoulder midpoint), cache units; None if too few frames."""
    ok = m[:, 1] & m[:, 2] & m[:, 49:77].all(1)
    if ok.sum() < 3:
        return None
    x = x[ok, :, :2].astype(np.float32)
    return np.median(x[:, 49:77].mean(1) - (x[:, 1] + x[:, 2]) / 2, 0)


def shoulder_repair(cache, t1, t2, test):
    """19 Dec: in the TEST clips the pose shoulders are misplaced relative to the face and hands (signer 2: hands stable vs
    the face but ~1 face width off vs the shoulders; face/shoulder width ratio unchanged). Shift hands + face of each test
    clip by (its face-shoulder offset - its signer's median training offset), i.e. put the shoulders where that signer's
    face says they are. Label-free (test landmarks + participant_id); training clips untouched."""
    tr = pd.concat([t1[["sequence_id", "participant_id"]], t2[["sequence_id", "participant_id"]]])
    target = {}
    for p, g in tr.groupby("participant_id"):
        o = [v for v in (_face_shoulder_offset(*cache[int(s_)]) for s_ in g.sequence_id) if v is not None]
        if o:
            target[p] = np.median(o, 0)
    out, shifts = dict(cache), []
    task = os.environ.get("NSL_SHREPAIR_TASK", "both")  # 19 Dec: t2 = recognition clips only (CV: shift hurts T2 -0.012, repair recovers it; T1 unaffected)
    rows = test if task == "both" else test[test.task_type == ("recognition" if task == "t2" else "translation")]
    for sid, pid in zip(rows.sequence_id, rows.participant_id):
        x, m = cache[int(sid)]
        o = _face_shoulder_offset(x, m)
        if o is None or pid not in target:
            continue
        d = o - target[pid]
        x = x.astype(np.float32).copy()
        x[:, 7:, :2] -= d
        x[~m] = 0
        out[int(sid)] = (x.astype(np.float16), m)
        shifts.append(float(np.linalg.norm(d)))
    print(f"shoulder-repair ({task}): shifted {len(shifts)}/{len(test)} test clips, median |shift| {np.median(shifts):.2f} shoulder widths", flush=True)
    return out


def _face_yaw(x, m):
    """19 Dec: per-clip median head yaw (deg) from the PCA plane normal of the 3D face points; None if too few frames."""
    fm = m[:, 49:77].all(1)
    if fm.sum() < 3:
        return None
    F = x[fm][:, 49:77].astype(np.float64); ys = []
    for f in F[:: max(1, len(F) // 12)]:
        n = np.linalg.svd(f - f.mean(0))[2][-1]
        n = -n if n[2] < 0 else n
        ys.append(np.degrees(np.arctan2(n[0], n[2])))
    return float(np.median(ys))


def deyaw_repair(cache, t1, t2, test):
    """19 Dec: test videos are filmed from the side (main test signers: yaw -24 / +37 deg vs ~+1..+5 in training, from the face
    plane normal). Shoulder-width normalisation then inflates everything by 1/cos(yaw). Per test clip with relative yaw d
    (clip yaw - signer's median training yaw): scale by cos(d) about the face centre, rotate the local hand shapes (about the
    wrist) and the face (about its centre) by -d around the vertical axis, and un-foreshorten global x offsets (planar assumption).
    NSL_DEYAW_FRAC scales d. Label-free (test landmarks + participant_id); training clips untouched."""
    tr = pd.concat([t1[["sequence_id", "participant_id"]], t2[["sequence_id", "participant_id"]]])
    target = {p: np.median([v for v in (_face_yaw(*cache[int(s_)]) for s_ in g.sequence_id) if v is not None]) for p, g in tr.groupby("participant_id")}
    frac = float(os.environ.get("NSL_DEYAW_FRAC", "1"))
    task = os.environ.get("NSL_DEYAW_TASK", "both")
    rows = test if task == "both" else test[test.task_type == ("recognition" if task == "t2" else "translation")]
    out, ds = dict(cache), []
    for sid, pid in zip(rows.sequence_id, rows.participant_id):
        x, m = cache[int(sid)]; y = _face_yaw(x, m)
        if y is None or pid not in target:
            continue
        d = frac * (y - target[pid]); r = np.radians(d); cs = np.cos(r)
        R = np.array([[np.cos(r), 0, -np.sin(r)], [0, 1, 0], [np.sin(r), 0, np.cos(r)]], np.float32)
        x = x.astype(np.float32).copy(); fm = m[:, 49:77].all(1)
        c = x[:, 49:77].mean(1); c[~fm] = np.median(c[fm], 0)               # per-frame face centre
        g = np.array([1, cs, cs], np.float32)
        if os.environ.get("NSL_DEYAW_MODE", "full") == "global":  # 19 Dec: only undo the 1/cos y/z inflation, no 3D rotation
            x[:, :77] = c[:, None] + (x[:, :77] - c[:, None]) * g
            x[~m] = 0
            out[int(sid)] = (x.astype(np.float16), m); ds.append(abs(d))
            continue
        x[:, 49:77] = c[:, None] + ((x[:, 49:77] - c[:, None]) * cs) @ R.T
        for off in (7, 28):
            w = x[:, off:off + 1].copy()
            x[:, off:off + 21] = c[:, None] + (w - c[:, None]) * g + ((x[:, off:off + 21] - w) * cs) @ R.T
        x[:, :7] = c[:, None] + (x[:, :7] - c[:, None]) * g
        x[~m] = 0
        out[int(sid)] = (x.astype(np.float16), m); ds.append(abs(d))
    print(f"deyaw-repair ({task}, frac {frac}): rotated {len(ds)}/{len(test)} test clips, median |yaw change| {np.median(ds):.1f} deg", flush=True)
    return out


def smooth_clip(x, m, sigma):
    """19 Dec: Gaussian temporal smoothing of every joint within its runs of present frames (missing frames untouched)."""
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    x = x.astype(np.float32).copy(); mf = m.astype(np.float32)
    for j in range(x.shape[1]):
        if not m[:, j].any():
            continue
        w = np.convolve(mf[:, j], k, mode="same")
        for c in range(3):
            v = np.convolve(x[:, j, c] * mf[:, j], k, mode="same")
            x[:, j, c] = np.where(m[:, j], v / np.maximum(w, 1e-6), 0)
    return x


def smooth_repair(cache, test):
    """19 Dec: test landmarks carry 4-9x the frame-to-frame jitter of training (audit_a_*.py); smooth TEST clips only.
    NSL_SMOOTH = sigma in frames; NSL_SMOOTH_TASK = t1|t2|both."""
    sg = float(os.environ.get("NSL_SMOOTH", "0")); task = os.environ.get("NSL_SMOOTH_TASK", "both")
    rows = test if task == "both" else test[test.task_type == ("recognition" if task == "t2" else "translation")]
    out = dict(cache)
    for sid in rows.sequence_id:
        x, m = cache[int(sid)]; out[int(sid)] = (smooth_clip(x, m, sg).astype(np.float16), m)
    print(f"smooth-repair ({task}): sigma {sg} on {len(rows)}/{len(test)} test clips", flush=True)
    return out


def zfix_repair(cache, test, k=1.0):
    """19 Dec: rebuild TEST cache entries with the training z convention (load_seq zfix)."""
    out = dict(cache)
    for sid, path in zip(test.sequence_id, test.path):
        out[int(sid)] = load_seq(path, zfix=k)
    print(f"zfix-repair (k={k}): rebuilt {len(test)} test clips", flush=True)
    return out


def setup():
    t1, t2, test, labels = load_tables()
    cache = torch.load(WORK / "cache.pt", weights_only=False)
    if os.environ.get("NSL_ZFIX") == "1":  # 19 Dec: test z convention -> training convention (first: rebuilds from raw files)
        cache = zfix_repair(cache, test)
    if float(os.environ.get("NSL_SMOOTH", "0")) > 0:  # 19 Dec: de-jitter test clips first
        cache = smooth_repair(cache, test)
    if os.environ.get("NSL_DEYAW") == "1":  # 19 Dec: test cameras turned 24-37 deg -> frontalise (before the shoulder repair)
        cache = deyaw_repair(cache, t1, t2, test)
    if os.environ.get("NSL_SHREPAIR") == "1":  # 19 Dec: test pose shoulders misplaced -> re-anchor on the face
        cache = shoulder_repair(cache, t1, t2, test)
    if os.environ.get("NSL_NOPOSE") == "1":  # 17 Dec: never use the unreliable pose points (nose, elbows, wrists)
        cache = mask_pose(cache)
    if os.environ.get("NSL_POSEFIX") == "1":
        tr_ids = [int(v) for v in t2.sequence_id[:400]]
        NOSE_FROM_LIPS[:] = np.median(np.concatenate([(cache[i][0][cache[i][1][:, 0] & cache[i][1][:, 49], 0, :2].astype(np.float32)
                                                       - cache[i][0][cache[i][1][:, 0] & cache[i][1][:, 49]][:, 49:69, :2].astype(np.float32).mean(1)) for i in tr_ids]), 0)
        n = 0
        task = os.environ.get("NSL_POSEFIX_TASK", "both")  # 17 Dec: t2 / t1 / both (test clips of that task only)
        keys = list(cache) if task == "both" else [int(v) for v in test.sequence_id[test.task_type == ("recognition" if task == "t2" else "translation")]]
        for k in keys:
            new = fix_pose(*cache[k])
            n += new[0] is not cache[k][0]
            cache[k] = new
        print(f"pose-fix: shifted pose points in {n} of {len(cache)} clips", flush=True)
    if ABL["trim"]:  # recognition clips only
        for s in [*t2.sequence_id, *test.sequence_id[test.task_type == "recognition"]]:
            cache[int(s)] = trim_idle(*cache[int(s)])
    sign_list = sorted(labels, key=labels.get)
    sign_index = {s: i for i, s in enumerate(sign_list)}
    vocab = sorted({w for ph in t1.phrase for w in metric._words(ph)})
    vocab_index = {w: i for i, w in enumerate(vocab)}
    bank = sorted(set(t1.phrase))
    pids = sorted(set(t2.participant_id.astype(str)))
    PID.update({int(s): pids.index(str(p)) for s, p in zip(t2.sequence_id, t2.participant_id)})
    PID_STR.update({int(s): str(p) for s, p in zip(t2.sequence_id, t2.participant_id)})
    CFG["n_pid"] = len(pids)
    return t1, t2, test, sign_list, sign_index, vocab_index, bank, cache


PID_STR = {}  # T2 training sequence_id -> participant id string (D29 cross-signer split)
PID = {}  # T2 training sequence_id -> participant index (D31 adversary only)
TAUS = [0.25, 0.5, 1, 2, 4, 8, 16, 1e6]


def cmd_cv(args):
    t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = setup()
    U_full = utility_matrix(bank)
    bank_pos = {ph: i for i, ph in enumerate(bank)}
    rng = np.random.default_rng(args.seed)
    repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
    folds = rng.permutation(len(t1)) % 5
    oof_logits = np.zeros((len(t1), len(vocab_index)), np.float32)
    t2_scores, dump = [], {"folds": folds}
    for f in range(args.folds):
        # T2 hold-out, redrawn per fold (D18): one sample from every sign with 2+ examples
        frng = np.random.default_rng(args.seed * 100 + f)
        val2 = {int(frng.choice(ix)) for ix in repeated}
        t2_tr = [(int(r.sequence_id), sign_index[r.sign], r.sign) for i, r in t2.iterrows() if i not in val2]
        t2_va = t2.loc[sorted(val2)]
        if f == 0:
            print(f"T2 train {len(t2_tr)} / hold-out {len(t2_va)}; T1 rows {len(t1)}, vocab {len(vocab_index)}, "
                  f"bank {len(bank)}", flush=True)
        tr = t1[folds != f]
        va = t1[folds == f]
        model = train_model(cache, t2_tr, list(zip(tr.sequence_id.astype(int), tr.phrase)), len(sign_list),
                            vocab_index, args.epochs, args.seed + f, log=f"fold {f}")
        # T2
        qcache = cache
        if getattr(args, "shift_eval", False):  # Final: score hold-outs under simulated test conditions
            qcache = dict(cache)
            srng = np.random.default_rng(12345)
            for sid in t2_va.sequence_id:
                qcache[int(sid)] = eval_shift(*cache[int(sid)], srng)
        sl, _, em_va = predict(model, qcache, [int(s) for s in t2_va.sequence_id], L_T2)
        _, _, em_tr = predict(model, cache, [s for s, _, _ in t2_tr], L_T2)
        tr_lab = np.array([i for _, i, _ in t2_tr])
        dump |= {f"va_em{f}": em_va, f"tr_em{f}": em_tr}
        if os.environ.get("NSL_YAWCV") == "1":  # 19 Dec: hold-outs seen through a camera turned 20-37 deg (random side)
            yrng = np.random.default_rng(777 + f); ycache = dict(qcache)
            for sid in t2_va.sequence_id:
                x_, m_ = qcache[int(sid)]
                ycache[int(sid)] = (yaw_view(x_, m_, yrng.choice([-1, 1]) * yrng.uniform(20, 37)).astype(np.float16), m_)
            dump[f"va_em{f}_yaw"] = predict(model, ycache, [int(s) for s in t2_va.sequence_id], L_T2)[2]
            # 19 Dec: + de-yawed versions (full 3D, per-signer training target) and the same for T1 hold-outs
            _f2 = pd.DataFrame({"sequence_id": t2_va.sequence_id.values, "participant_id": t2_va.participant_id.values, "task_type": "recognition"})
            yfix = deyaw_repair(ycache, t1, t2, _f2)
            dump[f"va_em{f}_yawfix"] = predict(model, yfix, [int(s) for s in t2_va.sequence_id], L_T2)[2]
            yc1 = dict(cache)
            for sid in va.sequence_id:
                x_, m_ = cache[int(sid)]
                yc1[int(sid)] = (yaw_view(x_, m_, yrng.choice([-1, 1]) * yrng.uniform(20, 37)).astype(np.float16), m_)
            _f1 = pd.DataFrame({"sequence_id": va.sequence_id.values, "participant_id": va.participant_id.values, "task_type": "translation"})
            yf1 = deyaw_repair(yc1, t1, t2, _f1); q1y = [int(x) for x in va.sequence_id]
            for nm_, cc_ in (("yaw", yc1), ("yawfix", yf1)):
                dump.setdefault(f"t1_wl_{nm_}", np.zeros((len(t1), len(vocab_index)), np.float32))[folds == f] = predict(model, cc_, q1y, L_T1)[1]
        if os.environ.get("NSL_ZCV") == "1":  # 19 Dec: hold-outs get the REAL test z-convention offsets (test raw - zfixed, random test clip of the same task)
            if "_zdel" not in globals():
                _fx = zfix_repair(cache, test)
                globals()["_zdel"] = {tk: [(cache[int(s_)][0][:, 7:77, 2].astype(np.float32) - _fx[int(s_)][0][:, 7:77, 2].astype(np.float32))
                                           for s_ in test.sequence_id[test.task_type == tk]] for tk in ("recognition", "translation")}
            zrng = np.random.default_rng(31 + f)
            def _zabs(src, sids_, tk):
                out_ = {}
                for sid_ in sids_:
                    x_, m_ = src[sid_]; dl = _zdel[tk][int(zrng.integers(len(_zdel[tk])))]
                    ix_ = np.rint(np.linspace(0, len(dl) - 1, len(x_))).astype(int)
                    x_ = x_.astype(np.float32).copy(); x_[:, 7:77, 2] += dl[ix_]; x_[~m_] = 0
                    out_[sid_] = (np.clip(x_, -10, 10).astype(np.float16), m_)
                return out_
            q2_ = [int(x) for x in t2_va.sequence_id]
            dump[f"va_em{f}_zabs"] = predict(model, _zabs(qcache, q2_, "recognition"), q2_, L_T2)[2]
            q1_ = [int(x) for x in va.sequence_id]
            dump.setdefault("t1_wl_zabs", np.zeros((len(t1), len(vocab_index)), np.float32))[folds == f] = predict(model, _zabs(cache, q1_, "translation"), q1_, L_T1)[1]
        if os.environ.get("NSL_SHCV") == "1":  # 19 Dec: simulate the test shoulder misplacement (hands+face shifted 0.41 sw) and its repair
            tgt = {}
            for p_, g_ in pd.concat([t1[["sequence_id", "participant_id"]], t2[["sequence_id", "participant_id"]]]).groupby("participant_id"):
                o_ = [v for v in (_face_shoulder_offset(*cache[int(s_)]) for s_ in g_.sequence_id) if v is not None]
                if o_:
                    tgt[p_] = np.median(o_, 0)
            hrng = np.random.default_rng(999 + f)
            def _shift(src, rows):
                sh, fx = {}, {}
                for sid_, pid_ in rows:
                    x_, m_ = src[sid_]
                    a_ = hrng.uniform(0, 2 * np.pi)
                    x_ = x_.astype(np.float32).copy()
                    x_[:, 7:, :2] += 0.41 * np.array([np.cos(a_), np.sin(a_)], np.float32)
                    x_[~m_] = 0
                    sh[sid_] = (x_.astype(np.float16), m_)
                    o_ = _face_shoulder_offset(x_, m_)
                    if o_ is not None and pid_ in tgt:
                        x_ = x_.copy()
                        x_[:, 7:, :2] -= o_ - tgt[pid_]
                        x_[~m_] = 0
                    fx[sid_] = (x_.astype(np.float16), m_)
                return sh, fx
            rows2 = [(int(a_), b_) for a_, b_ in zip(t2_va.sequence_id, t2_va.participant_id)]
            sh2, fx2 = _shift(qcache, rows2)
            dump[f"va_em{f}_shift"] = predict(model, sh2, [r[0] for r in rows2], L_T2)[2]
            dump[f"va_em{f}_shfix"] = predict(model, fx2, [r[0] for r in rows2], L_T2)[2]
            if SHIFT3:
                rows1 = [(int(a_), b_) for a_, b_ in zip(va.sequence_id, va.participant_id)]
                crng2 = np.random.default_rng(777 + f)
                c1b = {r[0]: pose_corrupt(*cache[r[0]], crng2, lh_drop=0.0) for r in rows1}
                sh1, fx1 = _shift(c1b, rows1)
                for nm_, cc_ in (("shift", sh1), ("shfix", fx1)):
                    dump.setdefault(f"t1_wl_{nm_}", np.zeros((len(t1), len(vocab_index)), np.float32))[folds == f] = predict(model, cc_, [r[0] for r in rows1], L_T1)[1]
        if MV > 0:  # 19 Dec: multi-view gallery / query embeddings
            dump[f"va_em{f}_mv"] = predict_mv(model, qcache, [int(s) for s in t2_va.sequence_id], L_T2, MV, 4242 + f)
            dump[f"tr_em{f}_mv"] = predict_mv(model, cache, [s for s, _, _ in t2_tr], L_T2, MV, 4343 + f)
        if SHIFT3:  # 17 Dec: also the label-free fixes applied to the corrupted hold-outs, and T1 under corruption
            for var in ("P1", "P2"):
                vq = {int(x): query_variant(*qcache[int(x)], var) for x in t2_va.sequence_id}
                dump[f"va_em{f}_{var}"] = predict(model, vq, [int(x) for x in t2_va.sequence_id], L_T2)[2]
            crng = np.random.default_rng(777 + f)
            c1 = {int(x): pose_corrupt(*cache[int(x)], crng, lh_drop=0.0) for x in va.sequence_id}
            for var in ("raw", "P1", "P2"):
                vq = {k: query_variant(*v, var) for k, v in c1.items()}
                dump.setdefault(f"t1_wl_{var}", np.zeros((len(t1), len(vocab_index)), np.float32))[folds == f] = predict(model, vq, [int(x) for x in va.sequence_id], L_T1)[1]
        sc = class_scores(sl, em_va, em_tr, tr_lab, len(sign_list))
        t2_scores.append({mode_name(m, a): score_t2([sign_list[i] for i in decide(sc[m], a)], list(t2_va.sign))
                          for m, a in T2_MODES})
        # D29: cross-signer accuracy = hold-outs whose true sign has no gallery clip by the same signer (the test-like case)
        q_pid = t2_va.participant_id.astype(str).values
        g_pid = {}
        for sid, lab, _ in t2_tr:
            g_pid.setdefault(lab, set()).add(PID_STR[sid])
        cross = np.array([q_pid[i] not in g_pid.get(sign_index[lbl], set()) for i, lbl in enumerate(t2_va.sign)])
        y_va = np.array([sign_index[x] for x in t2_va.sign])
        for m, a in T2_MODES:
            t2_scores[-1][mode_name(m, a)]["xacc"] = float((decide(sc[m], a) == y_va)[cross].mean())
        t2_scores[-1]["n_cross"] = {"t2": int(cross.sum())}
        print(f"  fold {f} T2 " + ", ".join(f"{k} {v['t2']}" for k, v in t2_scores[-1].items())
              + f" | cross-signer acc knn+assign {t2_scores[-1]['knn+assign']['xacc']:.3f} (n {int(cross.sum())})", flush=True)
        # T1
        _, wl, _ = predict(model, cache, [int(s) for s in va.sequence_id], L_T1)
        oof_logits[folds == f] = wl
    if args.dump:  # model outputs for post-hoc checks (dtw_cv.py)
        np.savez_compressed(WORK / f"oof{args.tag}.npz", t1_wl=oof_logits, **dump)
    # T1: tune tau, bank = training phrases of each fold (val phrases unseen)
    results = {}
    for tau in TAUS:
        preds = [None] * len(t1)
        for f in range(args.folds):
            tr_bank = sorted(set(t1.phrase[folds != f]))
            idx = [bank_pos[p] for p in tr_bank]
            B = bank_word_matrix(tr_bank, vocab_index)
            U = U_full[np.ix_(idx, idx)]
            vi = np.where(folds == f)[0]
            choice = mbr_decode(oof_logits[vi], B, U, tau)
            for r, c in zip(vi, choice):
                preds[r] = tr_bank[c]
        mask = [p is not None for p in preds]
        results[str(tau)] = score_t1([p for p in preds if p], list(t1.phrase[mask]))
        print(f"  T1 tau {tau}: {results[str(tau)]}", flush=True)
    # D25: length-normalised retrieval (gamma 1, tau 1), the adopted T1 rule
    preds = [None] * len(t1)
    for f in range(args.folds):
        tr_bank = sorted(set(t1.phrase[folds != f]))
        idx = [bank_pos[p] for p in tr_bank]
        B = bank_word_matrix(tr_bank, vocab_index)
        B = B / np.maximum(B.sum(1, keepdims=True), 1)
        vi = np.where(folds == f)[0]
        for r, c in zip(vi, mbr_decode(oof_logits[vi], B, U_full[np.ix_(idx, idx)], 1.0)):
            preds[r] = tr_bank[c]
    mask = [p is not None for p in preds]
    t1_g1 = score_t1([p for p in preds if p], list(t1.phrase[mask]))
    print(f"  T1 gamma 1 tau 1: {t1_g1}", flush=True)
    # D12: exact-match rate and the retrieval ceiling (best bank phrase per row under the true reference)
    in_bank, oracle = 0, [None] * len(t1)
    for f in range(args.folds):
        tr_bank = sorted(set(t1.phrase[folds != f]))
        for r in np.where(folds == f)[0]:
            ref = t1.phrase.iloc[r]
            in_bank += ref in set(tr_bank)
            oracle[r] = max(tr_bank, key=lambda c: utility(c, ref))
    om = [o is not None for o in oracle]  # Final: score only completed folds (fixes --folds < 5)
    oracle_score = score_t1([o for o in oracle if o is not None], list(t1.phrase[om]))
    print(f"  T1 val phrases found exactly in the fold bank: {in_bank}/{len(t1)}; oracle ceiling {oracle_score}", flush=True)
    best_tau = max(TAUS, key=lambda t: results[str(t)]["t1"])
    n_cross = [s.pop("n_cross")["t2"] for s in t2_scores]
    names = list(t2_scores[0])
    t2_xacc = {m: round(float(np.mean([s[m]["xacc"] for s in t2_scores])), 4) for m in names}
    t2_mean = {m: round(float(np.mean([s[m]["t2"] for s in t2_scores])), 4) for m in names}
    t2_std = {m: round(float(np.std([s[m]["t2"] for s in t2_scores])), 4) for m in names}
    t2_parts = {m: {k: round(float(np.mean([s[m][k] for s in t2_scores])), 4) for k in ("t2_accuracy", "t2_macro_f1")}
                for m in names}
    best_t2 = max(t2_mean, key=t2_mean.get)
    summary = {"version": "v2", "ablation": {k: v for k, v in ABL.items() if v}, "label_smoothing": CFG["ls"], "cos_head": CFG["cos"] and CFG["cos_m"], "epochs": args.epochs, "folds": args.folds, "t2_mean": t2_mean, "t2_seed_std": t2_std,
               "t2_components": t2_parts, "t2_mode": best_t2,
               "t1_by_tau": results, "best_tau": best_tau, "t1_gamma1_tau1": t1_g1,
               "t2_cross_signer_acc": t2_xacc, "t2_n_cross": n_cross,
               "est_g1_fixed": round(0.5 * t2_mean["knn+assign"] + 0.5 * t1_g1["t1"], 4),
               "t1_constant_prediction": best_tau >= 1e6,  # D15: True means the T1 model adds nothing
               "t1_exact_in_bank": in_bank, "t1_oracle": oracle_score,
               "est_final": round(0.5 * t2_mean[best_t2] + 0.5 * results[str(best_tau)]["t1"], 4)}
    (WORK / f"cv_v2_e{args.epochs}{args.tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def shoulder_roll(xyz, m):
    """Median roll (rad) of the shoulder line in a cached clip (joint 1 = left shoulder, 2 = right shoulder)."""
    ok = m[:, 1] & m[:, 2]
    if not ok.any():
        return 0.0
    v = xyz[ok, 1, :2].astype(np.float32) - xyz[ok, 2, :2].astype(np.float32)
    return float(np.median(np.arctan2(v[:, 1], v[:, 0])))


def test_canon(cache, t1, t2, test):
    """Final round (Dec 15 analysis): the test camera is rolled 5-10 deg relative to training for the same signers.
    Rotate each TEST clip so its shoulder roll equals its signer's median training roll. Uses test landmarks and
    test.csv participant_id only (no labels). Training clips are untouched."""
    tr = pd.concat([t1[["sequence_id", "participant_id"]], t2[["sequence_id", "participant_id"]]])
    target = {p: float(np.median([shoulder_roll(*cache[int(s)]) for s in g.sequence_id])) for p, g in tr.groupby("participant_id")}
    glob = float(np.median(list(target.values())))
    out, rots = dict(cache), []
    for sid, pid in zip(test.sequence_id, test.participant_id):
        xyz, m = cache[int(sid)]
        a = float(np.clip(target.get(pid, glob) - shoulder_roll(xyz, m), -math.radians(15), math.radians(15)))  # cap: bad shoulder fits
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
        x = xyz.astype(np.float32).copy()
        x[..., :2] = x[..., :2] @ R.T
        x[~m] = 0
        out[int(sid)] = (x.astype(np.float16), m)
        rots.append(math.degrees(a))
    print(f"test-canon: rotated {len(rots)} test clips, median {np.median(rots):+.1f} deg, |max| {np.abs(rots).max():.1f} deg", flush=True)
    if CFG.get("test_align"):
        out = test_align(out, t1, t2, test)
    return out


MOVING = [3, 4, 5, 6] + list(range(7, 49))  # elbows, wrists, both hands


def _xy_stats(cache, sids):
    pts = []
    for s in sids:
        x, m = cache[int(s)]
        sel = m[:, MOVING]
        pts.append(x[:, MOVING, :2].astype(np.float32)[sel])
    p = np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)
    return p.mean(0), p.std(0) + 1e-3, len(p)


def test_align(cache, t1, t2, test):
    """Final round (Dec 15 analysis): for the same signers, test hands sit ~1 shoulder-width lower and further out.
    Per signer and task, affinely map the test clips' arm/hand xy distribution (mean, std per axis) onto that signer's
    training distribution. Label-free: test landmarks + participant_id only."""
    out = dict(cache)
    for (pid, task), g in test.groupby(["participant_id", "task_type"]):
        tr = (t1 if task == "translation" else t2)
        ref = tr[tr.participant_id == pid].sequence_id
        if len(ref) < 10:  # too few same-task clips: use all of this signer's training clips
            ref = pd.concat([t1, t2])[lambda d: d.participant_id == pid].sequence_id
        if len(ref) < 10 or len(g) < 10:  # small groups give noisy statistics
            continue
        mu_tr, sd_tr, _ = _xy_stats(out, ref)
        mu_te, sd_te, _ = _xy_stats(out, g.sequence_id)
        k = np.clip(sd_tr / sd_te, 0.5, 2.0)
        for sid in g.sequence_id:
            x, m = out[int(sid)]
            x = x.astype(np.float32).copy()
            x[..., :2] = (x[..., :2] - mu_te) * k + mu_tr
            x[~m] = 0
            out[int(sid)] = (x.astype(np.float16), m)
        print(f"test-align {task[:5]} signer {sorted(test.participant_id.unique()).index(pid)}: n {len(g)}, "
              f"shift {np.round(mu_tr - mu_te, 2)}, scale {np.round(k, 2)}", flush=True)
    return out


def cmd_full(args):
    t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = setup()
    cv = {} if args.tau and args.t2_mode else json.loads((WORK / f"cv_v2_e{args.epochs}.json").read_text())
    tau, t2_mode = args.tau or cv["best_tau"], args.t2_mode or cv["t2_mode"]
    t2_all = [(int(r.sequence_id), sign_index[r.sign], r.sign) for r in t2.itertuples()]
    t1_all = list(zip(t1.sequence_id.astype(int), t1.phrase))
    te2 = test[test.task_type == "recognition"]
    te1 = test[test.task_type == "translation"]
    tr_lab = np.array([i for _, i, _ in t2_all])
    base_mode, assign = t2_mode.split("+")[0], t2_mode.endswith("+assign")
    S = np.zeros((len(te2), len(sign_list)))
    W = np.zeros((len(te1), len(vocab_index)))
    qcache = test_canon(cache, t1, t2, test) if args.test_canon else cache  # Final: label-free test-time roll fix
    for s in range(args.seeds):
        if args.load:  # Final: reuse the weights a previous `full` run saved in NSL_WORK
            model = Net(len(sign_list), len(vocab_index)).to(DEV)
            model.load_state_dict(torch.load(WORK / f"model_seed{s}.pt", map_location=DEV))
            model.eval()
        else:
            model = train_model(cache, t2_all, t1_all, len(sign_list), vocab_index, args.epochs, 1000 + s + int(os.environ.get("NSL_SEED_OFF", "0")), log=f"seed {s}")
            torch.save(model.state_dict(), WORK / f"model_seed{s}.pt")
        sl, _, em = predict(model, qcache, [int(x) for x in te2.sequence_id], L_T2)
        _, _, em_tr = predict(model, cache, [x for x, _, _ in t2_all], L_T2)
        _, wl, _ = predict(model, qcache, [int(x) for x in te1.sequence_id], L_T1)
        S += class_scores(sl, em, em_tr, tr_lab, len(sign_list))[base_mode] / args.seeds
        W += wl / args.seeds
    t2_pred = [sign_list[i] for i in decide(S, assign)]
    B = bank_word_matrix(bank, vocab_index)
    B = B / np.maximum(B.sum(1, keepdims=True), 1) ** args.gamma  # D25 length normalisation
    U = utility_matrix(bank)
    t1_pred = [bank[c] for c in mbr_decode(W, B, U, tau)]
    pred = dict(zip(te2.sequence_id, t2_pred)) | dict(zip(te1.sequence_id, t1_pred))
    sub = pd.DataFrame({"sequence_id": test.sequence_id, "task_type": test.task_type,
                        "prediction": test.sequence_id.map(pred)})
    # hard checks
    assert len(sub) == len(test) and sub.sequence_id.is_unique
    assert (sub.task_type.values == test.task_type.values).all()
    assert sub.prediction.notna().all() and (sub.prediction.str.len() > 0).all()
    assert sub[sub.task_type == "recognition"].prediction.isin(sign_index).all()
    assert not sub[sub.task_type == "translation"].prediction.str.contains(r"[।.?!]$").any()
    out = WORK / args.out
    sub.to_csv(out, index=False, encoding="utf-8")
    print(f"wrote {out.name}: {len(sub)} rows; T2 mode {t2_mode}, tau {tau}, seeds {args.seeds}; "
          f"distinct T2 preds {sub[sub.task_type == 'recognition'].prediction.nunique()}, "
          f"distinct T1 preds {sub[sub.task_type == 'translation'].prediction.nunique()}")


# ── Option B: contrastive self-supervised pretraining on TRAINING inputs only ──
def window(xyz, m, rng, lo=30, hi=100):
    """Random sub-window of a long (T1) sequence, roughly the length of one sign."""
    T = len(xyz)
    n = int(rng.integers(lo, hi))
    if T <= n:
        return xyz, m
    s = int(rng.integers(0, T - n + 1))
    return xyz[s:s + n], m[s:s + n]


def two_views(cache, sids, rng):
    va, vb = [], []
    for sid in sids:
        xyz, m = cache[sid]
        if len(xyz) > 120:
            xyz, m = window(xyz, m, rng)
        for out in (va, vb):
            x, mm = augment(xyz, m, rng)
            x, mm = resample(x, mm, L_T2)
            out.append(feats(x, mm))
    return (torch.from_numpy(np.stack(va)).to(DEV), torch.from_numpy(np.stack(vb)).to(DEV))


def cmd_pretrain(args):
    """NT-Xent (SimCLR-style) on two augmentations of each training clip. Test inputs are never used (Rules §4a)."""
    t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = setup()
    if args.cv_safe:
        # For CV only: no clip that any CV fold scores. T2 hold-outs come only from signs with 2+ examples,
        # and every T1 clip is in some validation fold, so keep just T2 clips of single-example signs.
        counts = t2.sign.value_counts()
        sids = [int(s) for s, g in zip(t2.sequence_id, t2.sign) if counts[g] == 1]
    else:
        sids = [int(s) for s in t2.sequence_id] + [int(s) for s in t1.sequence_id]
    assert not set(sids) & set(int(s) for s in test.sequence_id)
    print(f"pretraining on {len(sids)} training clips ({'cv-safe' if args.cv_safe else 'all'})", flush=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Net(len(sign_list), len(vocab_index)).to(DEV)
    proj = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 128)).to(DEV)
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    bs = 128
    steps = math.ceil(len(sids) / bs) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    model.train()
    for ep in range(args.epochs):
        perm = rng.permutation(len(sids))
        for k in range(0, len(sids), bs):
            batch = [sids[i] for i in perm[k:k + bs]]
            if len(batch) < 8:
                continue
            a, b = two_views(cache, batch, rng)
            z = F.normalize(proj(torch.cat([model.embed(a), model.embed(b)])), dim=-1)
            n = len(batch)
            logits = z @ z.T / 0.1
            logits = logits.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=DEV), -1e4)
            target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(DEV)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        if (ep + 1) % 20 == 0 or ep == args.epochs - 1:
            print(f"  pretrain epoch {ep + 1}/{args.epochs} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    name = "pretrained_cvsafe.pt" if args.cv_safe else "pretrained.pt"
    torch.save(model.state_dict(), WORK / name)
    print(f"saved {name} from {len(sids)} training clips (no test inputs)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep")
    pt = sp.add_parser("pretrain")
    pt.add_argument("--epochs", type=int, default=150)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--cv-safe", action="store_true", help="exclude every clip any CV fold scores")
    c = sp.add_parser("cv")
    c.add_argument("--epochs", type=int, default=80)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--raw-velocity", action="store_true")
    c.add_argument("--v1-resample", action="store_true")
    c.add_argument("--mirror", action="store_true", help="D22: random left-right mirror augmentation")
    c.add_argument("--cos", action="store_true", help="D24: CosFace cosine sign head with margin")
    c.add_argument("--strong-aug", action="store_true", help="D26: speed, time-mask and joint-mask augmentation")
    c.add_argument("--t1w", type=float, default=3.0, help="D28: weight of the T1 bag-of-words loss")
    c.add_argument("--t1-nocrop", action="store_true", help="D30: no temporal crop/time mask on T1 clips")
    c.add_argument("--no-face", action="store_true", help="D34: drop face points")
    c.add_argument("--aug2", action="store_true", help="D33: rotation 30deg, shear, short time masks, finger dropout, speed 0.5-1.5")
    c.add_argument("--angles", action="store_true", help="D35: finger-joint bend-angle features")
    c.add_argument("--adv", type=float, default=0.0, help="D31: weight of the gradient-reversal signer adversary")
    c.add_argument("--cos-m", type=float, default=0.2)
    c.add_argument("--tta", action="store_true", help="D22: average predictions over original + mirror")
    c.add_argument("--prefetch", action="store_true", help="D39: build training batches on a background thread (same data stream)")
    c.add_argument("--amp", action="store_true", help="D39: fp16 mixed precision (CUDA with GradScaler; MPS autocast)")
    c.add_argument("--init", default=None)
    c.add_argument("--ls", type=float, default=0.1, help="T2 label smoothing (D16)")
    c.add_argument("--shift-aug", action="store_true", help="Final: test-condition augmentation")
    c.add_argument("--shift-eval", action="store_true", help="Final: score T2 hold-outs under simulated test conditions")
    c.add_argument("--arch", choices=["convtf", *BACKBONES], default="convtf", help="Final: encoder backbone")
    c.add_argument("--dump", action="store_true", help="Final: save fold embeddings and T1 word logits to NSL_WORK/oof<tag>.npz")
    fl = sp.add_parser("full")
    fl.add_argument("--epochs", type=int, default=80)
    fl.add_argument("--seeds", type=int, default=3)
    fl.add_argument("--tau", type=float, default=None)
    fl.add_argument("--t2-mode", choices=[mode_name(m, a) for m, a in T2_MODES], default=None)
    fl.add_argument("--out", default="submission.csv")
    fl.add_argument("--gamma", type=float, default=1.0, help="D25: T1 length normalisation (0 = pre-D25 behaviour)")
    fl.add_argument("--init", default=None)
    fl.add_argument("--ls", type=float, default=0.1)
    fl.add_argument("--shift-aug", action="store_true", help="Final: test-condition augmentation")
    fl.add_argument("--arch", choices=["convtf", *BACKBONES], default="convtf", help="Final: encoder backbone")
    fl.add_argument("--raw-velocity", action="store_true")
    fl.add_argument("--v1-resample", action="store_true")
    fl.add_argument("--mirror", action="store_true", help="D22: random left-right mirror augmentation")
    fl.add_argument("--cos", action="store_true", help="D24: CosFace cosine sign head with margin")
    fl.add_argument("--strong-aug", action="store_true", help="D26: speed, time-mask and joint-mask augmentation")
    fl.add_argument("--t1w", type=float, default=3.0, help="D28: weight of the T1 bag-of-words loss")
    fl.add_argument("--t1-nocrop", action="store_true", help="D30: no temporal crop/time mask on T1 clips")
    fl.add_argument("--no-face", action="store_true", help="D34: drop face points")
    fl.add_argument("--aug2", action="store_true", help="D33: rotation 30deg, shear, short time masks, finger dropout, speed 0.5-1.5")
    fl.add_argument("--angles", action="store_true", help="D35: finger-joint bend-angle features")
    fl.add_argument("--adv", type=float, default=0.0, help="D31: weight of the gradient-reversal signer adversary")
    fl.add_argument("--cos-m", type=float, default=0.2)
    fl.add_argument("--tta", action="store_true", help="D22: average predictions over original + mirror")
    fl.add_argument("--prefetch", action="store_true", help="D39: build training batches on a background thread (same data stream)")
    fl.add_argument("--amp", action="store_true", help="D39: fp16 mixed precision (CUDA with GradScaler; MPS autocast)")
    fl.add_argument("--load", action="store_true", help="Final: load model_seed*.pt from NSL_WORK instead of training")
    fl.add_argument("--test-canon", action="store_true", help="Final: rotate test clips to their signer's training shoulder roll")
    fl.add_argument("--test-align", action="store_true", help="Final: with --test-canon, align each test signer's arm/hand xy stats to their training stats")
    a = ap.parse_args()
    if a.cmd in ("cv", "full"):
        CFG["prefetch"], CFG["amp"], CFG["arch"] = a.prefetch, a.amp, a.arch
        CFG["test_align"] = getattr(a, "test_align", False)
        CFG["init"], CFG["ls"], CFG["cos"], CFG["cos_m"], CFG["t1w"] = a.init, a.ls, a.cos, a.cos_m, a.t1w
    if a.cmd in ("cv", "full"):
        ABL["raw_velocity"], ABL["v1_resample"] = a.raw_velocity, a.v1_resample
        ABL["mirror"], ABL["tta"], ABL["strong_aug"], ABL["t1_nocrop"] = a.mirror, a.tta, a.strong_aug, a.t1_nocrop
        CFG["adv"] = a.adv
        ABL["no_face"], ABL["aug2"], ABL["angles"], ABL["shift_aug"] = a.no_face, a.aug2, a.angles, a.shift_aug
        DIN = NJ * 3 * 2 + 42 * 3 + 4 + (30 if a.angles else 0)
    if a.cmd == "cv":
        a.tag = "".join("_" + k for k, v in ABL.items() if v) + ("_pretrained" if a.init else "") + (f"_ls{a.ls:g}" if a.ls != 0.1 else "") + (f"_cos{a.cos_m:g}" if a.cos else "") + (f"_t1w{a.t1w:g}" if a.t1w != 3.0 else "") + (f"_adv{a.adv:g}" if a.adv else "") + (f"_{a.arch}" if a.arch != "convtf" else "") + ("_shifteval" if a.shift_eval else "") + (f"_s{a.seed}" if a.seed else "")
    {"prep": cmd_prep, "pretrain": cmd_pretrain, "cv": cmd_cv, "full": cmd_full}[a.cmd](a)
