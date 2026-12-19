"""17 Dec: wider T2 sweep on saved CV dumps (no training): DTW feature kind x weight x model subset x query expansion.
Usage: NSL_TRIM=1 python dtw_sweep.py SEED=dumpA[+dumpB...] ...   (prints aggregates only, NDA)
Each dump set is a list of per-model OOF npz files from `nsl.py cv --dump` with the same seed.
"""
import itertools
import sys

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
pid, sid, y = t2.participant_id.astype(str).values, t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
KINDS = {"base": dict(), "spread": dict(palm=2.0, elbow=False, spread=True), "palm": dict(palm=2.0, elbow=False),
         "spread_elb": dict(palm=2.0, elbow=True, spread=True), "spread_p1": dict(palm=1.0, elbow=False, spread=True),
         "spread_p4": dict(palm=4.0, elbow=False, spread=True)}
WS = [1, 1.5, 2, 3, 4]
QE = [(0, 0)] + [(k, a) for k in (1, 3) for a in (0.3, 0.6)]


def qexp(q, g, k, a):
    """alpha query expansion on embeddings: add the mean of the query's top-k gallery neighbours."""
    if not k:
        return q
    mu = g.mean(0, keepdims=True)
    qq, gg = q - mu, g - mu
    qq /= np.linalg.norm(qq, axis=1, keepdims=True) + 1e-8
    gg /= np.linalg.norm(gg, axis=1, keepdims=True) + 1e-8
    top = np.argsort(-(qq @ gg.T), 1)[:, :k]
    return q + a * g[top].mean(1)


res = {}
for arg in sys.argv[1:]:
    seed, path = arg.split("=", 1)
    seed, Zs = int(seed), [dict(np.load(p)) for p in path.split("+")]
    names = [p.split("/")[-1][:40] for p in path.split("+")]
    subsets = {"all": list(range(len(Zs)))} | ({f"only{i}": [i] for i in range(len(Zs))} if len(Zs) > 1 else {})
    for f in range(5):
        frng = np.random.default_rng(seed * 100 + f)
        va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
        tr = np.setdiff1d(np.arange(len(t2)), va)
        q, srng = dict(cache), np.random.default_rng(12345)
        for s in sid[va]:
            q[s] = nsl.eval_shift(*cache[s], srng)
        dist = {k: dtw_t2.dtw_distances(q, sid[va], sid[tr], **kw) for k, kw in KINDS.items()}
        for sub, ix in subsets.items():
            for (k, w), (qk, qa) in itertools.product([(None, 0)] + [(k, w) for k in KINDS for w in WS], QE):
                if qk and (k not in ("spread", None) or w not in (0, 2)):
                    continue  # QE only on the main settings
                d = dist[k] if k else np.zeros((len(va), len(tr)), np.float32)
                S = np.mean([dtw_t2.fused_class_scores(qexp(Zs[i][f"va_em{f}"], Zs[i][f"tr_em{f}"], qk, qa), Zs[i][f"tr_em{f}"], y[tr], len(sign_list), d, w)
                             for i in ix], 0)
                p = S.argmax(1)
                t = nsl.score_t2([sign_list[i] for i in p], list(t2.sign.values[va]))["t2"]
                res.setdefault((sub, k or "none", w, qk, qa), {}).setdefault(seed, []).append(t)
    print(f"## seed {seed} done: {names}", flush=True)

rows = []
for key, by_seed in res.items():
    per = [np.mean(v) for v in by_seed.values()]
    rows.append((np.mean(per), key, per))
rows.sort(key=lambda r: -r[0])
for m, (sub, k, w, qk, qa), per in rows:
    print(f"{sub:6s} {k:10s} w{w:<4} qe k{qk} a{qa}: T2 {m:.4f} seeds {[round(x, 4) for x in per]}")
