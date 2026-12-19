"""19 Dec (Mac): weight of yaw-augmented T2 models in the score-average ensemble (as ens.py) and DTW weight; clean vs camera-yaw queries.
ryaw dumps work0/1/2 = yawaug 0/25/40, 3 folds, est_d2 DTW. Aggregates only."""
import os, sys, numpy as np
P = sys.argv[1:4]; sys.argv = [sys.argv[0], P[0], P[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = [dict(np.load(p)) for p in P]; WK = os.environ["NSL_WORK"]; res = {}
for f in range(3):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        for w in (1, 1.5, 2):
            S = [dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"], y[tr], len(sign_list), d, w) for z in Z]
            for name, wt in (("std only", (1, 0, 0)), ("X25-like 24:6 (std:yaw)", (24, 3, 3)), ("1:1", (2, 1, 1)), ("1:2", (1, 1, 1)), ("1:3", (2, 3, 3)),
                             ("yaw only (25+40)", (0, 1, 1)), ("yaw40 only", (0, 0, 1)), ("1:2 std:yaw40", (1, 0, 2))):
                Sm = sum(a * s for a, s in zip(wt, S)) / sum(wt)
                res.setdefault((qn, name, w), []).append(nsl.score_t2([sign_list[i] for i in Sm.argmax(1)], truth)["t2"])
for qn in ("clean", "yaw"):
    print(f"== {qn}")
    for name in dict.fromkeys(k[1] for k in res):
        print(f"  {name:26s} " + "  ".join(f"w{w}: {np.mean(res[(qn, name, w)]):.4f} {[round(x, 3) for x in res[(qn, name, w)]]}" for w in (1, 1.5)))
