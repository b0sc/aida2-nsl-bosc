"""D36 T2 re-ranking with angle-feature DTW (research session's posthoc_t2.py, packaged for ens.py).

sim' = zrow(centred cosine sim) - w * zrow(DTW distance on finger-bend + elbow angle sequences), per query over the
gallery; class score = max over the class's gallery clips; softmax at temp 1.0 (z-scored scale); then Hungarian.
OOF (e200, 3 seeds): cross-signer acc 0.0824 -> 0.1081 at w=2, winning every seed for w in 0.75-5.
"""
import numpy as np

import nsl

FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]


def bend(a, b, c):
    u, v = a - b, c - b
    return (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)


def angle_feats(xyz, m, L=32, palm=False, elbow=True, spread=False):
    """palm=True appends the unit palm normal of each hand (6 columns, zero when the hand is missing; D36b)."""
    xyz, m = nsl.resample(xyz.astype(np.float32), m, L)
    out = []
    for off in (7, 28):
        h, present = xyz[:, off:off + 21], m[:, off]
        for f in FINGERS:
            for j in range(1, 4):
                out.append(np.where(present, bend(h[:, f[j - 1]], h[:, f[j]], h[:, f[j + 1]]), 0.0))
    for s, e, w in ((1, 3, 5), (2, 4, 6)) if elbow else ():
        out.append(np.where(m[:, 0], bend(xyz[:, s], xyz[:, e], xyz[:, w]), 0.0))
    if palm:
        for off in (7, 28):
            h, present = xyz[:, off:off + 21], m[:, off]
            nrm = np.cross(h[:, 5] - h[:, 0], h[:, 17] - h[:, 0])
            nrm = nrm / (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-6)
            out += list(np.where(present[:, None], nrm, 0.0).T)
            if spread:  # angles between adjacent finger directions (thumb-index, index-middle, middle-ring, ring-little)
                for a_, b_ in ((1, 5), (5, 9), (9, 13), (13, 17)):
                    ta, tb = (4 if a_ == 1 else a_ + 3), b_ + 3
                    u, v = h[:, ta] - h[:, a_], h[:, tb] - h[:, b_]
                    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
                    out.append(np.where(present, cs, 0.0))
    return np.stack(out, 1).astype(np.float32)


def dtw_many(q, G):
    C = np.sqrt(((q[None, :, None, :] - G[:, None, :, :]) ** 2).sum(-1))
    N, L, _ = C.shape
    D = np.full((N, L + 1, L + 1), np.inf, np.float32)
    D[:, 0, 0] = 0
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, L, L] / (2 * L)


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def palm_columns(elbow=True, spread=False):
    """Indices of the palm-normal columns in angle_feats(palm=True, ...) output."""
    start = 30 + (2 if elbow else 0)
    per = 3 + (4 if spread else 0)
    return [start + k for k in range(3)] + [start + per + k for k in range(3)]


def dtw_distances(cache, q_sids, g_sids, palm=0.0, elbow=True, spread=False):
    """DTW distance matrix (queries x gallery); features std-normalised with gallery statistics.
    palm > 0 appends palm normals, up-weighted by `palm` after standardisation; elbow=False drops the 2 elbow angles
    (D36b: OOF best palm 2, no elbow, w 4)."""
    G = np.stack([angle_feats(*cache[int(s)], palm=palm > 0, elbow=elbow, spread=spread and palm > 0) for s in g_sids])
    Q = np.stack([angle_feats(*cache[int(s)], palm=palm > 0, elbow=elbow, spread=spread and palm > 0) for s in q_sids])
    sd = G.std((0, 1), keepdims=True) + 1e-6
    G, Q = G / sd, Q / sd
    if palm > 0:
        cols = palm_columns(elbow, spread)
        G[:, :, cols] *= palm
        Q[:, :, cols] *= palm
    return np.stack([dtw_many(q, G) for q in Q])


def fused_class_scores(em_q, em_g, g_lab, n_sign, dist, w, same=None, beta=0.0):
    """same: (queries x gallery) 1 where the gallery clip is by the query's signer; beta: D38 same-signer penalty."""
    mu = em_g.mean(0, keepdims=True)
    q, g = em_q - mu, em_g - mu
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    sim = zrow(q @ g.T) - w * zrow(dist)
    if beta and same is not None:
        sim = sim - beta * same
    K = np.full((len(q), n_sign), -1e9, np.float32)
    for j, c in enumerate(g_lab):
        np.maximum(K[:, c], sim[:, j], out=K[:, c])
    K[K < -1e8] = sim.min() - 1
    return nsl.softmax_np(K, 1.0)
