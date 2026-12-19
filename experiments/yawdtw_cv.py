"""19 Dec: labelled check of de-yaw for the T2 DTW (aggregates only, NDA). fixcv hold-outs (folds 0-2) seen through a camera turned
20-37 deg (random side, nsl.yaw_view), then nsl.deyaw_repair (per-signer training yaw target). T2 score of DTW-only and of
kNN(clean dump embeddings)+DTW w2: clean / yawed / yawed+de-yaw. usage: python yawdtw_cv.py T2DUMP"""
import os, sys
import numpy as np, pandas as pd
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(sys.argv[1])); WK = os.environ["NSL_WORK"]; res = {}
for f in range(3):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    yrng = np.random.default_rng(4242 + f); yc = dict(cache)
    for s in sid[va]:
        x, m = cache[s]; yc[s] = (nsl.yaw_view(x, m, yrng.choice([-1, 1]) * yrng.uniform(20, 37)).astype(np.float16), m)
    fake = pd.DataFrame({"sequence_id": sid[va], "participant_id": t2.participant_id.values[va], "task_type": "recognition"})
    fx = nsl.deyaw_repair(yc, t1, t2, fake)
    for name, c in (("clean", cache), ("camera yaw", yc), ("yaw + de-yaw", fx)):
        q = {s: nsl.trim_idle(*c[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
        d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
        truth = list(t2.sign.values[va])
        for w in (99, 2):
            S = -d if w == 99 else dtw_t2.fused_class_scores(Z[f"va_em{f}"], Z[f"tr_em{f}"], y[tr], len(sign_list), d, w)
            pred = [t2.sign.values[tr][i] for i in S.argmax(1)] if w == 99 else [sign_list[i] for i in S.argmax(1)]
            res.setdefault((name, "DTW only" if w == 99 else "kNN+DTW w2"), []).append(nsl.score_t2(pred, truth)["t2"])
    print(f"fold {f} done", flush=True)
for k, v in res.items():
    print(f"[{k[1]:10s}] {k[0]:13s}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
