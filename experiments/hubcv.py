"""19 Dec: hub correction for T2 kNN on v3-corrupted queries (same folds/queries as fixcv.py, pose-trim DTW w2 baseline = 0.1783).
usage: NSL_DATA=... NSL_WORK=... python hubcv.py T2DUMP.npz   (aggregates only, NDA)"""
import sys
import numpy as np
src = open("fixcv.py").read().split("# ---- T2")[0]
dump = sys.argv[1]; sys.argv = [sys.argv[0], dump, dump]
exec(src)  # setup: nsl, dtw_t2, t2, cache, sid, y, repeated, sign_list, TRIM

def topk_mean(S, k, axis):
    return -np.sort(-S, axis=axis).take(range(k), axis=axis).mean(axis)

def class_max(sim, g_lab, n):
    K = np.full((len(sim), n), -1e9, np.float32)
    for j, c in enumerate(g_lab):
        np.maximum(K[:, c], sim[:, j], out=K[:, c])
    return K.argmax(1)

Z = dict(np.load(dump)); res = {}
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    q_ = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    d = dtw_t2.dtw_distances(q_, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
    eq, eg = Z[f"va_em{f}"], Z[f"tr_em{f}"]
    mu = eg.mean(0, keepdims=True)
    q = (eq - mu); q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    g = (eg - mu); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-8
    C = q @ g.T
    GG = g @ g.T; np.fill_diagonal(GG, -9)
    zd = dtw_t2.zrow(d)
    # DTW hubness: gallery clips that are close to everything (small mean distance to other queries)
    variants = {"base": C}
    for k in (5, 10, 20):
        variants[f"csls_gal k{k}"] = 2 * C - topk_mean(GG, k, 1)[None, :]          # reference = other gallery clips
        variants[f"csls_qry k{k}"] = 2 * C - topk_mean(C, k, 0)[None, :]           # reference = the query batch (transductive)
    for t in (0.05, 0.1):
        P = np.exp((C - C.max()) / t); variants[f"invsoftmax t{t}"] = np.log(P / P.sum(0, keepdims=True) + 1e-12)
    for name, S in variants.items():
        for w in (1, 2, 3):
            pred = class_max(dtw_t2.zrow(S) - w * zd, y[tr], len(sign_list))
            res.setdefault((name, w), []).append(nsl.score_t2([sign_list[i] for i in pred], list(t2.sign.values[va]))["t2"])
        # also correct DTW hubs: subtract per-gallery mean z-distance over queries
        pred = class_max(dtw_t2.zrow(S) - 2 * (zd - zd.mean(0, keepdims=True)), y[tr], len(sign_list))
        res.setdefault((name + " +dtwhub", 2), []).append(nsl.score_t2([sign_list[i] for i in pred], list(t2.sign.values[va]))["t2"])
    # hub diagnostic: max number of queries whose top-1 gallery clip is the same clip
    top = (dtw_t2.zrow(C) - 2 * zd).argmax(1)
    print(f"fold {f} done; queries {len(va)}, max queries sharing one top-1 clip {np.bincount(top).max()}, distinct top-1 {len(set(top))}", flush=True)
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1]))[:20]:
    print(f"{k[0]:22s} w{k[1]}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
