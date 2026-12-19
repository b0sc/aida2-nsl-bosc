"""19 Dec: corruption-pair NAP (aggregates only, NDA). Nuisance subspace = top-k eigen-directions of (clean - corrupted) embedding
differences of the SAME clip (label-free; corruption = the dump's simulated test condition). Cross-fitted: estimate on one half of the
hold-out clips, evaluate kNN(+DTW) on the other half, swap. usage: python pairnap_cv.py DUMP.npz SUFFIX[,SUFFIX2]"""
import os, sys
import numpy as np
dump, sufs = sys.argv[1], sys.argv[2].split(","); sys.argv = [sys.argv[0], dump, dump]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(dump)); WK = os.environ["NSL_WORK"]
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
res = {}
for f in range(K):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); mu = Z[f"tr_em{f}"].mean(0); G = unit(Z[f"tr_em{f}"] - mu)
    C = unit(Z[f"va_em{f}"] - mu)
    for suf in sufs:
        if f"va_em{f}{suf}" not in Z: continue
        Q = unit(Z[f"va_em{f}{suf}"] - mu); half = np.random.default_rng(f).permutation(len(va)) % 2
        for k in (0, 2, 4, 8, 16):
            pred = np.empty(len(va), object); pred0 = np.empty(len(va), object)
            for h in (0, 1):
                est, ev = half != h, half == h
                Dif = C[est] - Q[est]; U = np.linalg.eigh(Dif.T @ Dif)[1][:, ::-1][:, :k]
                proj = (lambda A: A - (A @ U) @ U.T) if k else (lambda A: A)
                for w, out in ((2, pred), (0, pred0)):
                    S = dtw_t2.fused_class_scores(proj(Q[ev]), proj(G), y[tr], len(sign_list), d[ev], w)
                    out[ev] = [sign_list[i] for i in S.argmax(1)]
            truth = list(t2.sign.values[va])
            res.setdefault((suf, k, 2), []).append(nsl.score_t2(list(pred), truth)["t2"]); res.setdefault((suf, k, 0), []).append(nsl.score_t2(list(pred0), truth)["t2"])
            if k:  # also: does the projection hurt CLEAN queries? (estimated the same way)
                pass
    print(f"fold {f} done", flush=True)
for (suf, k, w), v in sorted(res.items()):
    print(f"[{suf:6s}] {'kNN    ' if w == 0 else 'kNN+DTW'} NAP k{k:2d}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
