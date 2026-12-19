"""19 Dec: corpus BLEU-4 is 0 when the scored set has no 4-gram match (68% of 15-clip, 42% of 35-clip draws for our CV preds).
Test hedges that raise P(at least one 4-gram match). Frequent n-grams come from each fold's TRAINING phrases only. Aggregates only (NDA).
usage: same args as t1pool.py"""
import os, sys
import numpy as np
from collections import Counter
src = open("t1pool.py").read()
src = src.split("# ---------- per-query posterior")[0].replace("exec(src)", "exec(src0)")
src0 = open("fixcv.py").read().split("# ---- T2")[0]
exec(src)
post = [None] * len(phr); fourg = {}
W = lambda s_: metric._words(s_)
for f in range(5):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
    tb = sorted(set(phr[ti]))
    B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    sc = WL[vi] @ B.T; sc = sc + 0.5 * sc.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    P = nsl.softmax_np(sc, 1.0); ix = [pos[p] for p in tb]; EU = P @ UF[np.ix_(ix, ix)].T
    df = Counter(g for p in tb for g in set(metric._ngrams(W(p), 4)))
    fourg[f] = [g for g, _ in df.most_common(5)]
    if f == 0:
        print(f"[info] fold0 training phrases {len(tb)}; top-5 4-gram doc freq {[df[g] for g in fourg[f]]} (share {df[fourg[f][0]] / len(tb):.3f})")
    for r, i in enumerate(vi):
        post[i] = (tb, P[r], EU[r], f)
ref_has = np.mean([any(g in metric._ngrams(W(phr[i]), 4) for g in fourg[folds[i]][:1]) for i in range(len(phr))])
print(f"[info] CV references containing their fold's most frequent training 4-gram: {ref_has:.3f}")

def run(mode, beta=0.0, k=1):
    out = []
    for i in range(len(phr)):
        tb, p, eu, f = post[i]
        gs = fourg[f][:k]
        if mode == "prefer":  # MBR bonus for bank phrases that contain a frequent 4-gram
            has = np.array([any(g in metric._ngrams(W(t), 4) for g in gs) for t in tb], float)
            out.append(tb[int((eu + beta * has).argmax())])
        else:
            best = tb[int(eu.argmax())]
            if mode == "append":
                for g in gs:
                    if g not in metric._ngrams(W(best), 4):
                        best = best + " " + " ".join(g)
            out.append(best)
    return out

def report(name, pred):
    full = nsl.score_t1(pred, list(phr))
    line = f"[T1] {name:22s} full {full['t1']:.4f} (bleu {full['t1_bleu4']:.4f} rouge {full['t1_rouge_l']:.4f} chrf {full['t1_chrf++']:.4f})"
    for n in (15, 35):
        r = np.random.default_rng(1)
        o = [nsl.score_t1([pred[j] for j in ix], [phr[j] for j in ix]) for ix in (r.choice(len(phr), n, replace=False) for _ in range(1000))]
        line += f" | n={n}: mean {np.mean([x['t1'] for x in o]):.4f}, bleu0 {np.mean([x['t1_bleu4'] == 0 for x in o]):.0%}"
    print(line, flush=True)

report("baseline", run("base"))
for k in (1, 2, 3):
    report(f"append top{k} 4-gram", run("append", k=k))
for beta in (0.005, 0.01, 0.02, 0.04):
    report(f"prefer top1 b{beta}", run("prefer", beta, 1))
    report(f"prefer top3 b{beta}", run("prefer", beta, 3))
