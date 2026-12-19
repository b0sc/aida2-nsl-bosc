"""19 Dec: T1 metric-aware output variants (double prediction, word append, hedging) on CV posteriors. Aggregates only (NDA).
usage: NSL_DATA=... NSL_WORK=work python t1hedge_cv.py DUMP.npz[,DUMP2...] KEY"""
import os, sys
import numpy as np
dumps, KEY = sys.argv[1].split(","), sys.argv[2]; sys.argv = [sys.argv[0], dumps[0], dumps[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
WK = os.environ["NSL_WORK"]; Zs = [dict(np.load(d)) for d in dumps]; Z = Zs[0]
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
phr = t1.phrase.values; folds = Z["folds"]
D = np.load(os.path.join(WK, "t1pool_D.npy")); UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
inv = {i: w for w, i in vocab_index.items()}
W = nsl.metric._words
def variants(P, tb, Bb, Wl):
    ix = [pos[p] for p in tb]; EU = P @ UF[np.ix_(ix, ix)].T; order = np.argsort(-EU, 1)
    wp = P @ Bb  # expected word presence (N,V)
    out = {}
    L = np.array([len(W(p)) for p in tb], float)
    for lam in (0.002, 0.005, 0.01, 0.02):
        out[f"d MBR+len {lam}"] = [tb[j] for j in (EU + lam * L).argmax(1)]
    for i in range(len(P)):
        t1p, t2p = tb[order[i, 0]], tb[order[i, 1]]; w1 = W(t1p)
        out.setdefault("a base", []).append(t1p)
        out.setdefault("b top1+top2", []).append(t1p + " " + t2p)
        out.setdefault("b2 top1+new words of top2", []).append(" ".join(w1 + [w for w in W(t2p) if w not in w1]))
        cand = [inv[j] for j in np.argsort(-wp[i]) if inv[j] not in w1]
        for k in (1, 2, 3, 5):
            out.setdefault(f"c top1+{k} words", []).append(" ".join(w1 + cand[:k]))
        conf = P[i].max()
        out.setdefault("e hedge top2 if conf<med", []).append((t1p + " " + t2p, t1p, conf))
        out.setdefault("e2 prepend 1 word", []).append(" ".join(cand[:1] + w1))
    c = np.array([x[2] for x in out["e hedge top2 if conf<med"]]); m = np.median(c)
    out["e hedge top2 if conf<med"] = [x[0] if x[2] < m else x[1] for x in out["e hedge top2 if conf<med"]]
    return out
res = {}
for f in range(K):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
    B = nsl.bank_word_matrix(tb, vocab_index); Bb = B.copy(); B = B / np.maximum(B.sum(1, keepdims=True), 1)
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    s = sum(z[KEY][vi] for z in Zs) / len(Zs) @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    P = nsl.softmax_np(s, 1.0)
    for name, pred in {k: v for k, v in variants(P, tb, Bb, None).items() if k.startswith(("a", "d"))}.items():  
        sc = nsl.score_t1(pred, list(phr[vi])); res.setdefault(name, []).append((sc["t1"], sc["t1_bleu4"], sc["t1_rouge_l"], sc["t1_chrf++"]))
    hl = sum(len(W(x)) for x in variants(P, tb, Bb, None)["a base"]); rl = sum(len(W(x)) for x in phr[vi])
    res.setdefault("_len ratio hyp/ref", []).append((hl / rl, 0, 0, 0))
for n, v in res.items():
    v = np.array(v); print(f"{n:28s} t1 {v[:,0].mean():.4f} folds {np.round(v[:,0],3).tolist()}  bleu {v[:,1].mean():.4f} rouge {v[:,2].mean():.4f} chrf {v[:,3].mean():.4f}")
