"""19 Dec: expected Kaggle score per candidate from CV predictions (v3-corrupted queries), via the official metric.score entry point.
Candidates differ only in T1 (T2 = X15 setting: kNN + pose-trim angle DTW w2). Simulates public (15 T1 + 37 T2) and private (35 + 87) slices.
usage: NSL_DATA=... NSL_WORK=... python est.py T2DUMP.npz CONVTF,CONF,TCN,GRU   (aggregates only, NDA)"""
import os, sys
import numpy as np
import pandas as pd
src0 = open("fixcv.py").read().split("# ---- T2")[0]
exec(src0)  # nsl, dtw_t2, t1, t2, bank, vocab_index, cache, sid, y, repeated, sign_list, TRIM
metric = nsl.metric; WK = os.environ["NSL_WORK"]
# ---- T2 predictions (X15 setting) ----
Z = dict(np.load(sys.argv[1])); t2p, t2r = [], []
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    cf = os.path.join(WK, f"est_d2_{f}.npy")
    if os.path.exists(cf):
        d = np.load(cf)
    else:
        srng = np.random.default_rng(12345 + f)
        qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
        q_ = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
        d = dtw_t2.dtw_distances(q_, sid[va], sid[tr], palm=2.0, elbow=False, spread=True); np.save(cf, d)
    S = dtw_t2.fused_class_scores(Z[f"va_em{f}"], Z[f"tr_em{f}"], y[tr], len(sign_list), d, 2)
    t2p += [sign_list[i] for i in S.argmax(1)]; t2r += list(t2.sign.values[va])
print(f"[T2] CV {nsl.score_t2(t2p, t2r)}  (n={len(t2r)})", flush=True)
# ---- T1 predictions per candidate ----
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
dumps = sys.argv[2].split(","); Zs = [np.load(f) for f in dumps]; folds = Zs[0]["folds"]
UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
def Dmat(trim):
    cf = os.path.join(WK, "t1pool_D.npy" if trim is None else f"est_D_{trim}.npy")
    if os.path.exists(cf):
        return np.load(cf)
    tf = TRIM[trim]
    srng = np.random.default_rng(777)
    qc = {s: nsl.pose_corrupt(*cache[s], srng, lh_drop=0.0) for s in sids}
    G = np.stack([dtw_t2.angle_feats(*tf(*cache[s]), L=64) for s in sids]); Q = np.stack([dtw_t2.angle_feats(*tf(*qc[s]), L=64) for s in sids])
    sd = G.std((0, 1), keepdims=True) + 1e-6
    D = np.stack([dtw_t2.dtw_many(q, G / sd) for q in Q / sd]); np.save(cf, D); return D
def t1_preds(members, trim):
    WL = np.mean([Zs[k]["t1_wl"] for k in members], 0); D = Dmat(trim); pred = np.empty(len(phr), object)
    for f in range(5):
        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
        B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
        dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
        s = WL[vi] @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
        P = nsl.softmax_np(s, 1.0); ix = [pos[p] for p in tb]
        pred[vi] = [tb[c] for c in (P @ UF[np.ix_(ix, ix)].T).argmax(1)]
    return list(pred)
CANDS = {"X15 (ConvTF T1)": ([0], None), "X16 (+BiGRU T1)": ([0, 3], None), "X17 (4 encoders T1)": ([0, 1, 2, 3], None), "X17h (+hand trim)": ([0, 1, 2, 3], "hand")}
T1P = {k: t1_preds(*v) for k, v in CANDS.items()}
def final(t1pred, t1ref, t2pred, t2ref):
    n1, n2 = len(t1ref), len(t2ref); ids = np.arange(n1 + n2)
    sol = pd.DataFrame({"sequence_id": ids, "task_type": ["translation"] * n1 + ["recognition"] * n2, "prediction": list(t1ref) + list(t2ref)})
    sub = pd.DataFrame({"sequence_id": ids, "task_type": ["translation"] * n1 + ["recognition"] * n2, "prediction": list(t1pred) + list(t2pred)})
    return metric.score(sol, sub, "sequence_id")
rng = np.random.default_rng(7)
draws = {sl: [(rng.choice(len(phr), a, replace=False), rng.choice(len(t2r), b, replace=False)) for _ in range(1000)] for sl, (a, b) in {"public": (15, 37), "private": (35, 87)}.items()}
res = {}
for k, p in T1P.items():
    full = final(p, phr, t2p, t2r); t1s = nsl.score_t1(p, list(phr))["t1"]
    line = f"[EST] {k:22s} CV final {full:.4f} (T1 {t1s:.4f})"
    for sl, dr in draws.items():
        v = np.array([final([p[i] for i in a], [phr[i] for i in a], [t2p[j] for j in b], [t2r[j] for j in b]) for a, b in dr]); res[(k, sl)] = v
        line += f" | {sl}: mean {v.mean():.4f} (5-95% {np.percentile(v, 5):.3f}-{np.percentile(v, 95):.3f})"
    print(line, flush=True)
base = "X15 (ConvTF T1)"
for k in T1P:
    if k != base:
        print(f"[PAIRED] {k:22s} beats X15 on the same slice: public {np.mean(res[(k, 'public')] > res[(base, 'public')]):.0%}, private {np.mean(res[(k, 'private')] > res[(base, 'private')]):.0%}; ties public {np.mean(res[(k, 'public')] == res[(base, 'public')]):.0%}")
