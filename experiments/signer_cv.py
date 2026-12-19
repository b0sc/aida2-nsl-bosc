"""19 Dec (Mac): does using the SIGNER help T2? (81% of test T2 clips come from one signer; signers repeat signs:
same-signer pairs 0.51 vs chance 0.26 among multi-clip classes.)
Same harness as fixcv.py (v3-corrupted queries, pose-trim DTW w2 = X15 setting). Sweeps:
  beta: same-signer term in fused_class_scores (positive = penalty, NEGATIVE = bonus)
  centre: subtract each signer's mean gallery embedding from that signer's queries and gallery clips
usage: NSL_DATA=... NSL_WORK=... python signer_cv.py T2DUMP.npz   (aggregates only, NDA)"""
import sys

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
sid, y = t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
pid = np.asarray(t2.participant_id.astype(str).values, dtype=object)
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
Z = dict(np.load(sys.argv[1]))


def centre(em_q, em_g, pq, pg):
    em_q, em_g = em_q.copy(), em_g.copy()
    for p in np.unique(pg):
        mu = em_g[pg == p].mean(0)
        em_g[pg == p] -= mu
        em_q[pq == p] -= mu
    return em_q, em_g


res, same_true = {}, []
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    q = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
    same = (pid[va][:, None] == pid[tr][None, :]).astype(np.float32)
    same_true.append(np.mean([(pid[tr][y[tr] == y[i]] == pid[i]).any() for i in va]))
    for cen in (False, True):
        eq, eg = Z[f"va_em{f}"], Z[f"tr_em{f}"]
        if cen:
            eq, eg = centre(eq, eg, pid[va], pid[tr])
        for beta in (1.0, 0.5, 0.0, -0.25, -0.5, -1.0):
            S = dtw_t2.fused_class_scores(eq, eg, y[tr], len(sign_list), d, 2.0, same, beta)
            res.setdefault((cen, beta), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], list(t2.sign.values[va]))["t2"])
    print(f"fold {f} done", flush=True)
print(f"hold-outs whose true class has a same-signer gallery clip: {np.mean(same_true):.2f}")
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"centre {str(k[0]):5s} beta {k[1]:+.2f}: T2 {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
