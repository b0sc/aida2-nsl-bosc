"""19 Dec: macro-F1 is over union(pred, ref) -> collapse the lowest-confidence T2 predictions into ONE dump label.
CV sweep on full folds and on public-size (37) / private-size (87) random slices. Aggregates only.
usage: python abstain_cv.py DUMP.npz [SUFFIX]"""
import os, sys
import numpy as np
D = sys.argv[1]; SUF = sys.argv[2] if len(sys.argv) > 2 else ""; sys.argv = [sys.argv[0], D, D]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(D)); WK = os.environ["NSL_WORK"]; M = nsl.metric
unit = lambda E, mu: (E - mu) / (np.linalg.norm(E - mu, axis=1, keepdims=True) + 1e-9)
t2score = lambda p, r: 0.4 * M._accuracy(p, r) + 0.6 * M._macro_f1(p, r)
FR = (0, .2, .4, .5, .6, .7, .8, .9, 1.0); DUMP = "__abstain__"
res = {}; srng = np.random.default_rng(7)
for f in range(3):
    frng = np.random.default_rng(f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    mu = Z[f"tr_em{f}"].mean(0)
    S = dtw_t2.fused_class_scores(unit(Z[f"va_em{f}{SUF}"], mu), unit(Z[f"tr_em{f}"], mu), y[tr], len(sign_list), d, 2)
    top = np.sort(S, 1)[:, ::-1]; conf = top[:, 0] - top[:, 1]   # margin
    pred = [sign_list[i] for i in S.argmax(1)]; order = np.argsort(conf)  # low confidence first
    ok = np.array([p == t for p, t in zip(pred, truth)])
    for q in FR:
        k = int(round(q * len(pred))); p2 = list(pred)
        for i in order[:k]: p2[i] = DUMP
        res.setdefault(("full", q), []).append(t2score(p2, truth))
        res.setdefault(("acc", q), []).append(np.mean([a == b for a, b in zip(p2, truth)]))
        res.setdefault(("lost", q), []).append(int(ok[order[:k]].sum()))
        for nm, n in (("pub37", 37), ("priv87", 87)):
            v = []
            for _ in range(300):
                ix = srng.choice(len(pred), n, replace=False)
                # threshold set on full fold (confidence rank), applied to slice
                v.append(t2score([p2[i] for i in ix], [truth[i] for i in ix]))
            res.setdefault((nm, q), []).append(np.mean(v))
    res.setdefault(("n", 0), []).append((len(pred), int(ok.sum()), len(set(pred)), len(set(truth))))
print(f"dump {os.path.basename(D)}{SUF}  folds (n, correct, distinct pred, distinct truth): {res[('n', 0)]}")
for q in FR:
    print(f"collapse {q:.0%}: T2 full {np.mean(res[('full', q)]):.4f} {[round(x, 3) for x in res[('full', q)]]}  pub37 {np.mean(res[('pub37', q)]):.4f}  priv87 {np.mean(res[('priv87', q)]):.4f}  acc {np.mean(res[('acc', q)]):.4f}  correct lost {res[('lost', q)]}")
