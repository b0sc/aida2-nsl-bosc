"""Does angle-DTW fusion help on the Final data under the simulated test shift? Needs `nsl.py cv --shift-eval --dump`.

usage: NSL_DATA=... NSL_WORK=... python dtw_cv.py SEED=a.npz[+b.npz ...] [...]   (aggregates only, NDA)
Several dumps joined by + are ensembled for T2; T1 uses the first one only (ASL-pretrained models never enter T1).
T2: kNN with/without DTW, scored on the same shifted hold-outs as cv. T1: weight of angle-DTW in phrase retrieval.
"""
import sys

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
pid, sid, y = t2.participant_id.astype(str).values, t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
KINDS = {"base": dict(), "noelb": dict(palm=2.0, elbow=False), "spread": dict(palm=2.0, elbow=False, spread=True)}
T2 = [(None, 0)] + [(k, w) for k in KINDS for w in (1, 2, 4)]
LAM = [0, 0.25, 0.5, 1.0]
U = nsl.utility_matrix(bank)
pos = {p: i for i, p in enumerate(bank)}
phr = t1.phrase.values
F = np.stack([dtw_t2.angle_feats(*cache[int(s)], L=64) for s in t1.sequence_id])
F /= F.std((0, 1), keepdims=True) + 1e-6
D1 = np.stack([dtw_t2.dtw_many(q, F) for q in F])
for arg in sys.argv[1:]:
    seed, path = arg.split("=", 1)
    seed, Zs = int(seed), [dict(np.load(p)) for p in path.split("+")]
    Z = Zs[0]
    folds = np.random.default_rng(seed).permutation(len(t1)) % 5
    assert all((z["folds"] == folds).all() for z in Zs), "dump does not match this seed"
    print(f"## {path}", flush=True)
    res = {}
    for f in range(5):
        frng = np.random.default_rng(seed * 100 + f)
        va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
        tr = np.setdiff1d(np.arange(len(t2)), va)
        q, srng = dict(cache), np.random.default_rng(12345)  # the same shifted clips as cmd_cv
        for s in sid[va]:
            q[s] = nsl.eval_shift(*cache[s], srng)
        seen = {}
        for i in tr:
            seen.setdefault(y[i], set()).add(pid[i])
        cross = np.array([pid[i] not in seen.get(y[i], ()) for i in va])
        dist = {k: dtw_t2.dtw_distances(q, sid[va], sid[tr], **kw) for k, kw in KINDS.items()}
        for k, w in T2:
            d = dist[k] if k else np.zeros((len(va), len(tr)), np.float32)
            S = np.mean([dtw_t2.fused_class_scores(z[f"va_em{f}"], z[f"tr_em{f}"], y[tr], len(sign_list), d, w) for z in Zs], 0)
            for assign in (False, True):
                p = nsl.decide(S, assign)
                t = nsl.score_t2([sign_list[i] for i in p], list(t2.sign.values[va]))["t2"]
                res.setdefault((k, w, assign), []).append((t, (p == y[va])[cross].mean()))
    for (k, w, assign), v in res.items():
        print(f"seed {seed} T2 {k or 'kNN only':8s} w{w} {'assign' if assign else 'argmax'}: T2 {np.mean(v, 0)[0]:.4f} cross {np.mean(v, 0)[1]:.4f}", flush=True)
    for lam in LAM:
        pred = np.empty(len(t1), object)
        for f in range(5):
            vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
            tb = sorted(set(phr[ti]))
            B = nsl.bank_word_matrix(tb, vocab_index)
            B = B / np.maximum(B.sum(1, keepdims=True), 1)
            dc = np.stack([D1[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
            s = Z["t1_wl"][vi] @ B.T
            s = s + lam * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
            ix = [pos[p] for p in tb]
            pred[vi] = [tb[c] for c in (nsl.softmax_np(s) @ U[np.ix_(ix, ix)].T).argmax(1)]
        print(f"seed {seed} T1 lam {lam}: {nsl.score_t1(list(pred), list(phr))}", flush=True)
