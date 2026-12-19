"""19 Dec: (1) local-vs-Kaggle scorer checks, (2) T1 MBR candidate pool beyond the 279 training phrases.
OOF setting = fixcv T1 (v3-corrupted queries, base angle DTW lam 0.5, no trim), T1 dumps averaged (comma list).
usage: NSL_DATA=... NSL_WORK=... python t1pool.py T2DUMP.npz T1DUMP[,T1DUMP...]   (aggregates only, NDA)"""
import os, sys, math
import numpy as np
import pandas as pd
src = open("fixcv.py").read().split("# ---- T2")[0]
exec(src)  # nsl, dtw_t2, t1, t2, bank, vocab_index, cache, TRIM
metric = nsl.metric
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
Zs = [np.load(f) for f in sys.argv[2].split(",")]
WL = np.mean([z["t1_wl"] for z in Zs], 0); folds = Zs[0]["folds"]
rng0 = np.random.default_rng(0)

# ---------- (1a) entry point == components, on a mixed-task frame ----------
ids = np.arange(len(phr) + 40)
sol = pd.DataFrame({"sequence_id": ids, "task_type": ["translation"] * len(phr) + ["recognition"] * 40,
                    "prediction": list(phr) + [f"c{i % 7}" for i in range(40)]})
sub = sol.copy(); sub["prediction"] = list(rng0.permutation(phr)) + [f"c{(i * 3) % 7}" for i in range(40)]
c = metric.compute_components(sol, sub, "sequence_id"); s = metric.score(sol, sub, "sequence_id")
print(f"[check] metric.score == 0.5*t1+0.5*t2: {abs(s - (0.5 * c['t1'] + 0.5 * c['t2'])) < 1e-12} ({s:.5f})")
print(f"[check] nsl.score_t1 == metric components: {nsl.score_t1(list(sub.prediction[:len(phr)]), list(phr))['t1'] == round(c['t1'], 4)}")

# ---------- DTW matrix (cached) ----------
Df = os.path.join(os.environ["NSL_WORK"], "t1pool_D.npy")
if os.path.exists(Df):
    D = np.load(Df)
else:
    srng = np.random.default_rng(777)
    qc = {s_: nsl.pose_corrupt(*cache[s_], srng, lh_drop=0.0) for s_ in sids}
    G = np.stack([dtw_t2.angle_feats(*cache[s_], L=64) for s_ in sids]); Q = np.stack([dtw_t2.angle_feats(*qc[s_], L=64) for s_ in sids])
    sd = G.std((0, 1), keepdims=True) + 1e-6
    D = np.stack([dtw_t2.dtw_many(q, G / sd) for q in Q / sd]); np.save(Df, D)
UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
print(f"[info] CV reference phrase also in its fold's training bank: {np.mean([(phr[i] in set(phr[folds != folds[i]])) for i in range(len(phr))]):.3f}")

# ---------- per-query posterior over training phrases ----------
post = [None] * len(phr)
for f in range(5):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
    tb = sorted(set(phr[ti]))
    B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    sc = WL[vi] @ B.T; sc = sc + 0.5 * sc.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    P = nsl.softmax_np(sc, 1.0)
    ix = [pos[p] for p in tb]; U = UF[np.ix_(ix, ix)]
    EU = P @ U.T
    for r, i in enumerate(vi):
        post[i] = (tb, P[r], EU[r])

def words(s): return metric._words(s)
def join(ws): return " ".join(ws)

def candidates(tb, p, eu, M=5, R=20):
    top = list(np.argsort(-eu)[:M]); refs = list(np.argsort(-p)[:R])
    C = {tb[k] for k in top} | {tb[k] for k in np.argsort(-p)[:M]}
    for k in top[:3]:
        w = words(tb[k])
        for a in range(len(w)):
            for b in range(a + 2, len(w) + 1):
                if b - a < len(w): C.add(join(w[a:b]))           # contiguous sub-spans (prefix/suffix/middle)
        for d in range(len(w)):
            if len(w) > 2: C.add(join(w[:d] + w[d + 1:]))        # drop one word
    pr = p[refs] / p[refs].sum()
    vote, place = {}, {}
    for k, wt in zip(refs, pr):
        w = words(tb[k])
        for j, t in enumerate(dict.fromkeys(w)):
            vote[t] = vote.get(t, 0) + wt; place.setdefault(t, []).append(w.index(t) / max(len(w) - 1, 1))
    for th in (0.15, 0.25, 0.35, 0.5):
        ws = sorted([t for t in vote if vote[t] >= th], key=lambda t: np.mean(place[t]))
        if ws: C.add(join(ws))
    return sorted(C), [tb[k] for k in refs], pr

def pick(i, alpha=0.0, pool=True):
    tb, p, eu = post[i]
    if not pool:
        return tb[int(eu.argmax())]
    C, refs, pr = candidates(tb, p, eu)
    sc = [sum(w * nsl.utility(c_, r) for r, w in zip(refs, pr)) + alpha * len(words(c_)) for c_ in C]
    return C[int(np.argmax(sc))]

def stats(pred):
    s_ = nsl.score_t1(list(pred), list(phr))
    lr = sum(len(words(a)) for a in pred) / sum(len(words(b)) for b in phr)
    return s_, lr

base = [pick(i, pool=False) for i in range(len(phr))]
s_, lr = stats(base); print(f"[T1] baseline MBR (bank only): {s_}  length ratio {lr:.3f}", flush=True)
res = {}
for alpha in (0.0, 0.005, 0.01, 0.02):
    pred = [pick(i, alpha) for i in range(len(phr))]
    s_, lr = stats(pred); res[alpha] = pred
    nb = np.mean([a not in set(bank) for a in pred])
    print(f"[T1] pool alpha {alpha}: {s_}  length ratio {lr:.3f}  constructed share {nb:.2f}", flush=True)

# ---------- (1b) public-size subsets: noise and BLEU-zero risk ----------
best_a = max(res, key=lambda a: nsl.score_t1(res[a], list(phr))["t1"])
for name, pred in (("baseline", base), (f"pool a{best_a}", res[best_a])):
    for n in (15, 35):
        out = []
        for _ in range(1000):
            ix = rng0.choice(len(phr), n, replace=False)
            out.append(nsl.score_t1([pred[k] for k in ix], [phr[k] for k in ix]))
        t = np.array([o["t1"] for o in out]); b0 = np.mean([o["t1_bleu4"] == 0 for o in out])
        print(f"[subset] {name:12s} n={n}: T1 mean {t.mean():.4f} sd {t.std():.4f} (5-95% {np.percentile(t, 5):.3f}-{np.percentile(t, 95):.3f}); BLEU-4 = 0 in {b0:.0%} of draws")
