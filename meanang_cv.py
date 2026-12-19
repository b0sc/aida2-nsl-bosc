"""19 Dec (Mac): NSL23 showed time-averaged hand angles beat DTW on static signs. Does a mean-angle distance term help
competition T2 on top of the X15 fusion? Same harness/folds as signer_cv.py (v3-corrupted queries, pose-trim, w2 DTW).
sim = zrow(cos) - w*zrow(dtw) - v*zrow(mean-angle distance); class score = max over class clips. Aggregates only (NDA).
usage: python meanang_cv.py T2DUMP.npz"""
import sys

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
sid, y = t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
Z = dict(np.load(sys.argv[1]))
KW = dict(palm=True, elbow=False, spread=True)
cols = dtw_t2.palm_columns(False, True)


def meanfeat(x, m):
    f = dtw_t2.angle_feats(x, m, L=32, **KW)
    return np.concatenate([f.mean(0), f.std(0)])


def fused(em_q, em_g, d, w, dm, v):
    mu = em_g.mean(0, keepdims=True)
    q, g = em_q - mu, em_g - mu
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-8
    sim = dtw_t2.zrow(q @ g.T) - w * dtw_t2.zrow(d) - v * dtw_t2.zrow(dm)
    K = np.full((len(q), len(sign_list)), -1e9, np.float32)
    for j, c in enumerate(y_tr):
        np.maximum(K[:, c], sim[:, j], out=K[:, c])
    return K


res = {}
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    y_tr = y[tr]
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    q = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
    MG = np.stack([meanfeat(*q[s]) for s in sid[tr]])
    MQ = np.stack([meanfeat(*q[s]) for s in sid[va]])
    sd = MG.std(0) + 1e-6
    dm = np.sqrt((((MQ / sd)[:, None] - (MG / sd)[None]) ** 2).sum(-1))
    for w in (1.5, 2.0):
        for v in (0.0, 0.25, 0.5, 1.0):
            K = fused(Z[f"va_em{f}"], Z[f"tr_em{f}"], d, w, dm, v)
            res.setdefault((w, v), []).append(nsl.score_t2([sign_list[i] for i in K.argmax(1)], list(t2.sign.values[va]))["t2"])
    # mean-angle alone and DTW alone, for reference
    for name, dist in (("meanang_only", dm), ("dtw_only", d)):
        K = np.full((len(va), len(sign_list)), -1e9)
        for j, c in enumerate(y_tr):
            np.maximum(K[:, c], -dist[:, j], out=K[:, c])
        res.setdefault((name, 0), []).append(nsl.score_t2([sign_list[i] for i in K.argmax(1)], list(t2.sign.values[va]))["t2"])
    print(f"fold {f} done", flush=True)
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"w {k[0]!s:12s} v {k[1]:<5}: T2 {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
