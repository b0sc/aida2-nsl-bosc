"""19 Dec: yaw-augmented models alone and added to a standard model, DTW weight sweep, clean vs camera-yaw queries (aggregates only).
usage: python yawens_cv.py BASE_DUMP YAW_DUMP"""
import os, sys
import numpy as np
A, B = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], A, A]
exec(open("fixcv.py").read().split("# ---- T2")[0])
ZA, ZB = dict(np.load(A)), dict(np.load(B)); WK = os.environ["NSL_WORK"]
unit = lambda E, mu: (E - mu) / (np.linalg.norm(E - mu, axis=1, keepdims=True) + 1e-9)
res = {}
for f in range(3):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    for qn, suf in (("clean", ""), ("camera yaw", "_yaw")):
        gA, gB = ZA[f"tr_em{f}"].mean(0), ZB[f"tr_em{f}"].mean(0)
        sets = {"standard": (unit(ZA[f"va_em{f}{suf}"], gA), unit(ZA[f"tr_em{f}"], gA)),
                "yaw-aug 40": (unit(ZB[f"va_em{f}{suf}"], gB), unit(ZB[f"tr_em{f}"], gB))}
        sets["standard + yaw-aug"] = tuple(np.concatenate([sets["standard"][i], sets["yaw-aug 40"][i]], 1) / np.sqrt(2) for i in (0, 1))
        for nm, (Q, G) in sets.items():
            for w in (0, 0.5, 1, 1.5, 2):
                S = dtw_t2.fused_class_scores(Q, G, y[tr], len(sign_list), d, w)
                res.setdefault((qn, nm, w), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
for qn in ("clean", "camera yaw"):
    print(f"== {qn}")
    for nm in ("standard", "yaw-aug 40", "standard + yaw-aug"):
        print(f"  {nm:20s} " + "  ".join(f"w{w}: {np.mean(res[(qn, nm, w)]):.4f}" for w in (0, 0.5, 1, 1.5, 2)))
