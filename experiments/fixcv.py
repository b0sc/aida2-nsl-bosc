"""18 Dec: do the pose-free trim and pose-free T1 DTW help under the measured test corruption (shift-eval v3)?
usage: NSL_DATA=... NSL_WORK=... python fixcv.py T2DUMP.npz T1DUMP.npz   (aggregates only, NDA)
Queries are corrupted with nsl.pose_corrupt (gallery clean), like the test. trim: none | pose (nsl.trim_idle) | hand (hand-model wrists + shoulder line)."""
import os
import sys
import numpy as np
import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
sid, y = t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]

def ymax(xyz, m, a, b):
    ok = m[:, a] | m[:, b]
    v = np.maximum(np.where(m[:, a], xyz[:, a, 1], -9), np.where(m[:, b], xyz[:, b, 1], -9))[ok]
    return np.median(v) if len(v) else np.nan

# elbow line = shoulder line + C, C from clean training clips (shoulders are not displaced in the test clips)
C = np.nanmedian([ymax(*cache[s], 3, 4) - ymax(*cache[s], 1, 2) for s in sid])
print(f"elbow-shoulder offset C {C:.3f}", flush=True)

def trim_hand(xyz, m, pad=2):
    hand = m[:, nsl.LH].any(1) | m[:, nsl.RH].any(1)
    wrist = np.minimum(np.where(m[:, 7], xyz[:, 7, 1], 9), np.where(m[:, 28], xyz[:, 28, 1], 9))
    sh = ymax(xyz, m, 1, 2)
    if np.isnan(sh):
        return xyz, m
    on = np.where(hand & (wrist < sh + C + 0.05))[0]
    if len(on) < 6:
        on = np.where(hand)[0]
    if len(on) < 6:
        return xyz, m
    a, b = max(0, on[0] - pad), on[-1] + pad + 1
    return xyz[a:b], m[a:b]

# sanity: on clean training clips the two trims should mostly agree
agree = np.mean([len(nsl.trim_idle(*cache[s])[0]) == len(trim_hand(*cache[s])[0]) for s in sid[:400]])
print(f"clean clips with identical trim length: {agree:.2f}", flush=True)
TRIM = {"none": lambda x, m: (x, m), "pose": nsl.trim_idle, "hand": trim_hand}

# ---- T2: X3 DTW (palm 2, no elbow, spread) on corrupted queries ----
Z = dict(np.load(sys.argv[1]))
res = {}
for f in range(0 if os.environ.get("FIXCV_T1ONLY") else 5):  # 19 Dec: FIXCV_T1ONLY=1 skips T2
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    for tn, tf in TRIM.items():
        q = {s: tf(*qc[s]) for s in sid[va]} | {s: tf(*cache[s]) for s in sid[tr]}
        d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
        for w in (0, 1, 2, 3):
            if w == 0 and tn != "none":
                continue
            S = dtw_t2.fused_class_scores(Z[f"va_em{f}"], Z[f"tr_em{f}"], y[tr], len(sign_list), d, w)
            res.setdefault((tn, w), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], list(t2.sign.values[va]))["t2"])
    print(f"T2 fold {f} done", flush=True)
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"T2 trim {k[0]:5s} w{k[1]}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")

# ---- T1: DTW kind x trim, corrupted queries vs clean gallery, X3 retrieval (tau 1, gamma 1 phrases) ----
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
Z1s = [np.load(f) for f in sys.argv[2].split(",")]  # 19 Dec: comma list = T1 ensemble (mean of t1_wl; same folds)
assert all((z["folds"] == Z1s[0]["folds"]).all() for z in Z1s)
Z1 = {"t1_wl": np.mean([z["t1_wl"] for z in Z1s], 0)}; folds = Z1s[0]["folds"]
srng = np.random.default_rng(777)
qc = {s: nsl.pose_corrupt(*cache[s], srng, lh_drop=0.0) for s in sids}  # T1 test kept left-hand rate
UF = nsl.utility_matrix(bank); pos = {p: i for i, p in enumerate(bank)}
KIND = {"base": dict(), "noelbow": dict(elbow=False), "spread": dict(palm=True, elbow=False, spread=True)}
res = {}
for tn, tf in TRIM.items():
    for kn, kw in KIND.items():
        G = np.stack([dtw_t2.angle_feats(*tf(*cache[s]), L=64, **kw) for s in sids])
        Q = np.stack([dtw_t2.angle_feats(*tf(*qc[s]), L=64, **kw) for s in sids])
        sd = G.std((0, 1), keepdims=True) + 1e-6
        D = np.stack([dtw_t2.dtw_many(q, G / sd) for q in Q / sd])
        for lam in (0.0, 0.25, 0.5, 1.0):
            if lam == 0 and (tn, kn) != ("none", "base"):
                continue
            pred = np.empty(len(t1), object)
            for f in range(5):
                vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
                tb = sorted(set(phr[ti]))
                B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
                dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
                s = Z1["t1_wl"][vi] @ B.T
                s = s + lam * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
                P = nsl.softmax_np(s, 1.0)
                ix = [pos[p] for p in tb]; U = UF[np.ix_(ix, ix)]
                pred[vi] = [tb[c] for c in (P @ U.T).argmax(1)]
            res[(tn, kn, lam)] = nsl.score_t1(list(pred), list(phr))["t1"]
    print(f"T1 trim {tn} done", flush=True)
for k, v in sorted(res.items(), key=lambda kv: -kv[1]):
    print(f"T1 trim {k[0]:5s} {k[1]:8s} lam {k[2]}: {v:.4f}")
