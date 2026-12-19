"""19 Dec: labelled check of temporal smoothing (aggregates only, NDA). Hold-outs get white jitter at roughly the test level measured by the
audit (hands sd 0.04, face sd 0.012, shoulder widths), then smoothing (sigma 1 / 1.5). T2: DTW-only and kNN(clean dump)+DTW w2 on fixcv
folds 0-2; T1: X17-like posterior + DTW lam 0.5 with hand trim (clean dump posteriors). usage: python smooth_cv.py T2DUMP T1DUMPS"""
import os, sys
import numpy as np
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(sys.argv[1])); res = {}
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x.astype(np.float16)
VAR = (("clean", None, 0), ("jitter", True, 0), ("jitter + smooth 1", True, 1.0), ("jitter + smooth 1.5", True, 1.5), ("clean + smooth 1", None, 1.0))
for f in range(3):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    for name, j, sg in VAR:
        rng = np.random.default_rng(55 + f); c = {}
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng) if j else x; c[s] = (nsl.smooth_clip(x, m, sg).astype(np.float16) if sg else x, m)
        q = {s: nsl.trim_idle(*c[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
        d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=2.0, elbow=False, spread=True); truth = list(t2.sign.values[va])
        res.setdefault(("T2 DTW only", name), []).append(nsl.score_t2([t2.sign.values[tr][i] for i in d.argmin(1)], truth)["t2"])
        S = dtw_t2.fused_class_scores(Z[f"va_em{f}"], Z[f"tr_em{f}"], y[tr], len(sign_list), d, 2)
        res.setdefault(("T2 kNN+DTW", name), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"T2 fold {f} done", flush=True)
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
Zs = [np.load(p) for p in sys.argv[2].split(",")]; WL = np.mean([z["t1_wl"] for z in Zs], 0); folds = Zs[0]["folds"]
UF = nsl.utility_matrix(bank); pos_ = {p: i for i, p in enumerate(bank)}
for name, j, sg in VAR:
    rng = np.random.default_rng(99); qc = {}
    for s in sids:
        x, m = cache[s]; x = jit(x, m, rng) if j else x; qc[s] = (nsl.smooth_clip(x, m, sg).astype(np.float16) if sg else x, m)
    pred = np.empty(len(phr), object)
    for f in range(5):
        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
        q = {sids[i]: nsl.trim_hand(*qc[sids[i]]) for i in vi} | {sids[i]: nsl.trim_hand(*cache[sids[i]]) for i in ti}
        D = dtw_t2.dtw_distances(q, list(sids[vi]), list(sids[ti]))
        B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
        dc = np.stack([D[:, phr[ti] == p].min(1) for p in tb], 1)
        s_ = WL[vi] @ B.T; s_ = s_ + 0.5 * s_.std(1, keepdims=True) * dtw_t2.zrow(-dc)
        P = nsl.softmax_np(s_, 1.0); ix = [pos_[p] for p in tb]
        pred[vi] = [tb[c] for c in (P @ UF[np.ix_(ix, ix)].T).argmax(1)]
    res[("T1 post+DTW", name)] = [nsl.score_t1(list(pred), list(phr))["t1"]]
    print(f"T1 {name} done", flush=True)
for k, v in res.items():
    print(f"[{k[0]:12s}] {k[1]:20s}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
