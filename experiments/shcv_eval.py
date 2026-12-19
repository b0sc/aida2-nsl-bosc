"""19 Dec: score a cv dump made with NSL_SHCV=1 / NSL_MV=n (folds 0..K-1): T2 (X15 setting, kNN + pose-trim DTW w2) and T1 (base DTW lam 0.5)
for base / simulated shoulder shift / shift+repair / multi-view. Uses est.py's cached DTW. Aggregates only (NDA).
usage: NSL_DATA=... NSL_WORK=work python shcv_eval.py DUMP.npz"""
import os, sys
import numpy as np
dump = sys.argv[1]; sys.argv = [sys.argv[0], dump, dump]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(dump)); WK = os.environ["NSL_WORK"]
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
res = {}
for f in range(K):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy"))
    for name, q, g in (("base", f"va_em{f}", f"tr_em{f}"), ("shoulder shift", f"va_em{f}_shift", f"tr_em{f}"), ("shift + repair", f"va_em{f}_shfix", f"tr_em{f}"),
                       ("camera yaw 20-37", f"va_em{f}_yaw", f"tr_em{f}"), ("yaw + 3D de-yaw", f"va_em{f}_yawfix", f"tr_em{f}"), ("test z convention", f"va_em{f}_zabs", f"tr_em{f}"), ("multi-view query", f"va_em{f}_mv", f"tr_em{f}"), ("multi-view gallery", f"va_em{f}", f"tr_em{f}_mv"), ("multi-view both", f"va_em{f}_mv", f"tr_em{f}_mv")):
        if q not in Z or g not in Z: continue
        for w in (0, 2):
            S = dtw_t2.fused_class_scores(Z[q], Z[g], y[tr], len(sign_list), d, w)
            res.setdefault((name, w), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], list(t2.sign.values[va]))["t2"])
for k, v in sorted(res.items(), key=lambda kv: (kv[0][1], -np.mean(kv[1]))):
    print(f"[T2] {k[0]:20s} dtw w{k[1]}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
phr = t1.phrase.values; folds = Z["folds"]; rows = folds < K
D = np.load(os.path.join(WK, "t1pool_D.npy")); UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
for name in ("t1_wl", "t1_wl_shift", "t1_wl_shfix", "t1_wl_yaw", "t1_wl_yawfix", "t1_wl_zabs"):
    if name not in Z: continue
    pred = np.empty(len(phr), object)
    for f in range(K):
        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
        B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
        dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
        s = Z[name][vi] @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
        P = nsl.softmax_np(s, 1.0); ix = [pos[p] for p in tb]
        pred[vi] = [tb[c] for c in (P @ UF[np.ix_(ix, ix)].T).argmax(1)]
    print(f"[T1] {name:12s}: {nsl.score_t1(list(pred[rows]), list(phr[rows]))}")
