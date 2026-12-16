"""T1 without retraining: DTW feature variants and a wider MBR hypothesis space, on saved variant-A word logits.

usage: NSL_DATA=... NSL_WORK=... python t1_cv.py SEED=oof.npz [...]   (aggregates only, NDA)
Hypotheses = training phrases plus their contiguous word spans; evidence (posterior) = training phrases only.
"""
import sys

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
KIND = {"base": dict(), "palm": dict(palm=True), "spread": dict(palm=True, elbow=False, spread=True)}
DIST = {}
for trim in (False, True):
    get = (lambda s: nsl.trim_idle(*cache[s])) if trim else (lambda s: cache[s])
    for k, kw in KIND.items():
        F = np.stack([dtw_t2.angle_feats(*get(s), L=64, **kw) for s in sids])
        F /= F.std((0, 1), keepdims=True) + 1e-6
        DIST[k + ("+trim" if trim else "")] = np.stack([dtw_t2.dtw_many(q, F) for q in F])
DIST["base&spread trim"] = DIST["base+trim"] / DIST["base+trim"].mean() + DIST["spread+trim"] / DIST["spread+trim"].mean()
spans = {}  # hypothesis -> training phrases it comes from
for p in bank:
    w = p.split()
    for i in range(len(w)):
        for j in range(i + 1, len(w) + 1):
            if j - i >= 2 or len(w) == 1:
                spans.setdefault(" ".join(w[i:j]), set()).add(p)
hyps = list(bank) + sorted(set(spans) - set(bank))
print(len(bank), "phrases,", len(hyps), "hypotheses", flush=True)
cf = nsl.WORK / "utility_spans.npy"
U = np.load(cf) if cf.exists() else np.array([[nsl.utility(h, r) for r in bank] for h in hyps], np.float32)
np.save(cf, U)
pos = {p: i for i, p in enumerate(bank)}
res = {}
for arg in sys.argv[1:]:
    seed, path = arg.split("=", 1)
    Z = np.load(path)
    folds = Z["folds"]
    for name, D in DIST.items():
        for lam in (0.5, 1.0):
            for tau in (1.0, 0.5):
                for space in ("phrases", "spans"):
                    pred = np.empty(len(t1), object)
                    for f in range(5):
                        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
                        tb = sorted(set(phr[ti]))
                        B = nsl.bank_word_matrix(tb, vocab_index)
                        B = B / np.maximum(B.sum(1, keepdims=True), 1)
                        dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
                        s = Z["t1_wl"][vi] @ B.T
                        s = s + lam * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
                        P = nsl.softmax_np(s, tau)
                        ts = set(tb)
                        rows = [pos[p] for p in tb]
                        if space == "spans":  # only spans of this fold's training phrases
                            rows += [i for i in range(len(bank), len(hyps)) if spans[hyps[i]] & ts]
                        E = P @ U[np.ix_(rows, [pos[p] for p in tb])].T
                        pred[vi] = [hyps[rows[c]] for c in E.argmax(1)]
                    res.setdefault((name, lam, tau, space), []).append(nsl.score_t1(list(pred), list(phr)))
for k, v in sorted(res.items(), key=lambda kv: -np.mean([x["t1"] for x in kv[1]])):
    print(k, f"mean {np.mean([x['t1'] for x in v]):.4f}", "seeds", [x["t1"] for x in v], "bleu", round(np.mean([x["t1_bleu4"] for x in v]), 4))
