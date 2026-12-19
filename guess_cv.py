"""19 Dec: is guessing better than the model? T1 constant/guess baselines vs model, posterior temperature (model -> uniform guess),
confidence hybrid; T2 frequency guess. Official metric, same folds. Aggregates only.
usage: python guess_cv.py T1DUMP.npz KEY"""
import os, sys, collections
import numpy as np
dump, KEY = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], dump, dump]
exec(open("fixcv.py").read().split("# ---- T2")[0])
WK = os.environ["NSL_WORK"]; Z = dict(np.load(dump)); W = nsl.metric._words
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
phr = t1.phrase.values; folds = Z["folds"]
D = np.load(os.path.join(WK, "t1pool_D.npy")); UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
sc = lambda pred, ref: nsl.score_t1(pred, ref)
res = collections.defaultdict(list)
for f in range(K):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti])); ref = list(phr[vi]); trref = list(phr[ti])
    B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    s = Z[KEY][vi] @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    ix = [pos[p] for p in tb]; U = UF[np.ix_(ix, ix)]
    # model at temperatures (tau large -> uniform posterior = pure guess)
    for tau in (0.5, 1, 2, 4, 8, 1e9):
        P = nsl.softmax_np(s / tau, 1.0); pred = [tb[j] for j in (P @ U.T).argmax(1)]
        r = sc(pred, ref); res[f"model tau {tau:g}"].append((r["t1"], len(set(pred))))
    # guess 1: one constant "most central" training phrase (chosen on train fold only)
    c = tb[U.mean(1).argmax()]; r = sc([c] * len(vi), ref); res["GUESS constant central phrase"].append((r["t1"], 1))
    # guess 2: random training phrase (expected)
    rng = np.random.default_rng(f); rr = [sc(list(rng.choice(tb, len(vi))), ref)["t1"] for _ in range(20)]
    res["GUESS random phrase"].append((np.mean(rr), 0))
    # guess 3: greedy constant word sequence built on TRAIN refs, evaluated on val
    cnt = collections.Counter(w for p in trref for w in W(p)); cand = [w for w, _ in cnt.most_common(60)]
    seq, best = [], 0.0
    for _ in range(10):
        trial = [(sc([" ".join(seq + [w])] * len(trref), trref)["t1"], w) for w in cand if w not in seq]
        v, w = max(trial)
        if v <= best: break
        best, seq = v, seq + [w]
    r = sc([" ".join(seq)] * len(vi), ref); res["GUESS greedy frequent-word sentence"].append((r["t1"], len(seq)))
    # hybrid: model when confident, constant guess otherwise
    P = nsl.softmax_np(s, 1.0); pred = [tb[j] for j in (P @ U.T).argmax(1)]; conf = P.max(1)
    for q in (0.25, 0.5):
        th = np.quantile(conf, q); hp = [p if cf >= th else c for p, cf in zip(pred, conf)]
        res[f"HYBRID low-conf {int(q*100)}% -> constant"].append((sc(hp, ref)["t1"], 0))
for n, v in res.items():
    v = np.array(v, float); print(f"T1 {n:40s} {v[:,0].mean():.4f} folds {np.round(v[:,0],3).tolist()}  (aux {v[:,1].mean():.1f})")
# T2 guess: most frequent training class for every query (same hold-out folds as kNN CV)
for f in range(3):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    mf = collections.Counter(t2.sign.values[tr]).most_common(1)[0][0]; truth = list(t2.sign.values[va])
    r = nsl.score_t2([mf] * len(va), truth); res["T2 GUESS most frequent class"].append(r["t2"])
print(f"T2 GUESS most frequent class: {np.mean(res['T2 GUESS most frequent class']):.4f}   (model kNN+DTW CV 0.1805)")
