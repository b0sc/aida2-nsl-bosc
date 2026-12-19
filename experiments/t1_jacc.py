"""19 Dec (Mac): T1 decision benchmark (aggregates only, NDA): MBR with the metric utility vs word-Jaccard utility vs plain argmax,
plus constant-phrase and random baselines. Posterior = 4-arch v3 dumps word logits + DTW lam 0.5 (cached t1pool_D)."""
import os, sys
import numpy as np
import dtw_t2, nsl
import metric
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
phr = t1.phrase.values
Z1 = [np.load(p) for p in sys.argv[1].split("+")]; WL = np.mean([z["t1_wl"] for z in Z1], 0); folds = Z1[0]["folds"]
D = np.load(os.path.join(os.environ["NSL_WORK"], "t1pool_D.npy")); UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
W = [set(metric._words(p)) for p in bank]
J = np.array([[len(a & b) / max(len(a | b), 1) for b in W] for a in W], np.float32)
res = {}; rng = np.random.default_rng(0)
for k in ("MBR metric utility (current)", "MBR word-Jaccard", "MBR 0.5 metric + 0.5 Jaccard", "argmax posterior (no MBR)", "constant best phrase", "random training phrase"):
    res[k] = np.empty(len(phr), object)
for f in range(5):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
    B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    s = WL[vi] @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    P = nsl.softmax_np(s, 1.0); ix = [pos[p] for p in tb]
    U, Jt = UF[np.ix_(ix, ix)], J[np.ix_(ix, ix)]
    res["MBR metric utility (current)"][vi] = [tb[c] for c in (P @ U.T).argmax(1)]
    res["MBR word-Jaccard"][vi] = [tb[c] for c in (P @ Jt.T).argmax(1)]
    res["MBR 0.5 metric + 0.5 Jaccard"][vi] = [tb[c] for c in (P @ (0.5 * U + 0.5 * Jt).T).argmax(1)]
    res["argmax posterior (no MBR)"][vi] = [tb[c] for c in P.argmax(1)]
    res["constant best phrase"][vi] = tb[int(U.mean(0).argmax())]
    res["random training phrase"][vi] = list(rng.choice(phr[ti], len(vi)))
for k, v in res.items():
    print(f"[T1] {k:32s}: {nsl.score_t1(list(v), list(phr))['t1']:.4f}")
