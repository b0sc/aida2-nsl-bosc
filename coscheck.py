"""19 Dec: CosFace no-pose dump vs baseline no-pose dump, T2 with DTW weights 0-3 and an embedding-average ensemble. Aggregates only."""
import os, sys
import numpy as np
A, Bf = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], A, A]
exec(open("fixcv.py").read().split("# ---- T2")[0])
ZA, ZB = dict(np.load(A)), dict(np.load(Bf)); WK = os.environ["NSL_WORK"]; res = {}
def l2(x): return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy"))
    V = {"baseline": (ZA[f"va_em{f}"], ZA[f"tr_em{f}"]), "cosface": (ZB[f"va_em{f}"], ZB[f"tr_em{f}"]),
         "avg base+cos": (l2(ZA[f"va_em{f}"]) + l2(ZB[f"va_em{f}"]), l2(ZA[f"tr_em{f}"]) + l2(ZB[f"tr_em{f}"]))}
    for name, (q, g) in V.items():
        for w in (0, 1, 1.5, 2, 3):
            S = dtw_t2.fused_class_scores(q, g, y[tr], len(sign_list), d, w)
            res.setdefault((name, w), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], list(t2.sign.values[va]))["t2"])
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1]))[:12]:
    print(f"{k[0]:14s} dtw w{k[1]}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
