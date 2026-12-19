"""19 Dec approach 3 CV: remove minority-signer (T2 < 50 clips) clips from the gallery. Aggregates only.
usage: python dropsig_cv.py DUMP.npz [SUFFIX]"""
import os, sys
import numpy as np
D = sys.argv[1]; SUF = sys.argv[2] if len(sys.argv) > 2 else ""; sys.argv = [sys.argv[0], D, D]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(D)); WK = os.environ["NSL_WORK"]
unit = lambda E, mu: (E - mu) / (np.linalg.norm(E - mu, axis=1, keepdims=True) + 1e-9)
cnt = t2.participant_id.value_counts(); major = t2.participant_id.map(cnt).values >= 50
r = {"all signers": [], "minority signers removed": []}; info = []
for f in range(3):
    frng = np.random.default_rng(f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va]); mu = Z[f"tr_em{f}"].mean(0)
    Q, G = unit(Z[f"va_em{f}{SUF}"], mu), unit(Z[f"tr_em{f}"], mu)
    for nm, keep in (("all signers", np.ones(len(tr), bool)), ("minority signers removed", major[tr])):
        S = dtw_t2.fused_class_scores(Q, G[keep], y[tr][keep], len(sign_list), d[:, keep], 2)
        if nm != "all signers":
            S[:, ~np.isin(np.arange(len(sign_list)), y[tr][keep])] = -np.inf
        r[nm].append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    lost = len(set(y[tr]) - set(y[tr][major[tr]])); info.append((int((~major[tr]).sum()), lost, int(sum(t in set(np.array(sign_list)[list(set(y[tr]) - set(y[tr][major[tr]]))]) for t in truth))))
print(f"{os.path.basename(D)}{SUF}: (gallery clips removed, classes lost, hold-out queries whose class was lost) per fold {info}")
for k, v in r.items():
    print(f"  {k:26s} {np.mean(v):.4f} folds {[round(x, 3) for x in v]}")
