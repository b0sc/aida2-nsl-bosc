"""17 Dec: label-free check of the pose fix. Median NN cosine of test clips to training clips (centred embeddings) vs
in-distribution reference (training clips of the test signers, leave-one-out). Variants: raw / P1 (wrists+nose) / P2 (+elbows masked).
usage: python proxy2.py MODEL.pt[@angles] ...   Aggregates only (NDA)."""
import os, sys
import numpy as np
import torch
import nsl

specs = sys.argv[1:]
if os.environ.get("ARCH"): nsl.CFG["arch"] = os.environ["ARCH"]
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
tr_ids = [int(v) for v in t2.sequence_id[:400]]
nsl.NOSE_FROM_LIPS[:] = np.median(np.concatenate([(raw[i][0][raw[i][1][:, 0] & raw[i][1][:, 49], 0, :2].astype(np.float32)
    - raw[i][0][raw[i][1][:, 0] & raw[i][1][:, 49]][:, 49:69, :2].astype(np.float32).mean(1)) for i in tr_ids]), 0)
V = {"raw": raw}
for name, el in (("P1", False), ("P2", True)):
    nsl.FIX_ELBOW = el
    V[name] = {k: nsl.fix_pose(*v) for k, v in raw.items()}
def fix_q(xyz, m, thr=0.25):
    """Variant Q: pose is right; shift hand + face landmarks by -(hand wrist - pose wrist)."""
    t = nsl.pose_offset(xyz, m)
    if t is None or np.linalg.norm(t) < thr:
        return xyz, m
    x = xyz.astype(np.float32).copy()
    x[:, 7:, :2] -= t
    x[~m] = 0
    return x.astype(xyz.dtype), m


V["Q"] = {k: fix_q(*v) for k, v in raw.items()}
models = []
for sp in specs:
    f, _, o = sp.partition("@")
    nsl.ABL["angles"] = "angles" in o
    nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + (30 if "angles" in o else 0)
    m = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV)
    m.load_state_dict(torch.load(f, map_location=nsl.DEV))
    models.append((m.eval(), "angles" in o))


def emb(c, sids, L):
    out = []
    for m, ang in models:
        nsl.ABL["angles"] = ang
        nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + (30 if ang else 0)
        out.append(nsl.predict(m, c, [int(x) for x in sids], L)[2])
    return np.mean(out, 0)


def unit(e, mu):
    e = e - mu
    return e / np.linalg.norm(e, axis=1, keepdims=True)


for task, tr, L in (("recognition", t2, nsl.L_T2), ("translation", t1, nsl.L_T1)):
    te = test[test.task_type == task]
    g = emb(raw, tr.sequence_id, L)
    mu = g.mean(0, keepdims=True)
    gs = unit(g, mu)
    same = tr.participant_id.isin(set(te.participant_id)).values
    S = gs[same] @ gs.T
    S[np.arange(same.sum()), np.where(same)[0]] = -1
    line = f"{task[:5]}: ref {np.median(S.max(1)):.3f}"
    for name, c in V.items():
        q = unit(emb(c, te.sequence_id, L), mu)
        line += f" | {name} {np.median((q @ gs.T).max(1)):.3f}"
    print(line, flush=True)
