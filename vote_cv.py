"""19 Dec: X29-X33 grid (weights, DTW, A1 curve, A2 PCA-Jaccard, A3). Based on: local score of X28 = X27 T2 setup (yawaug 0/25/40 dumps weighted 2:3:3, DTW w1) + A2 PCA-hist+Jaccard re-rank + A3 minority-signer
gallery removal. Clean and camera-yaw queries (handsig features from jittered+smoothed queries, as handsig_cv). Aggregates only.
usage: python x28_cv.py DUMP0 DUMP25 DUMP40"""
import os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
P = sys.argv[1:4]; sys.argv = [sys.argv[0], P[0], P[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
import hand_sig as H
Z = [dict(np.load(p)) for p in P]; WK = os.environ["NSL_WORK"]; WT = (2, 3, 3)
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x
def zr(D):
    D = np.where(np.isfinite(D), D, np.nan); return np.nan_to_num((D - np.nanmean(D, 1, keepdims=True)) / (np.nanstd(D, 1, keepdims=True) + 1e-6), nan=0.0)
G = {s: H.clip_feats(*cache[s]) for s in sid}
major = t2.participant_id.map(t2.participant_id.value_counts()).values >= 50
ncls = len(sign_list); res = {}
WTS = {'2:3:3': (2, 3, 3), '1:1:2': (1, 1, 2), '0:1:1': (0, 1, 1)}; DWS = (1,); A2L = (1, 2); A1L = (0, 2)
PRED = {}
for f in range(3):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    fr = np.concatenate([G[s]["shape"][::3] for s in sid[tr] if G[s] is not None]); pca = PCA(16, random_state=0).fit(fr)
    km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
    hist = lambda F, k: np.full(k, 1.0 / k) if F is None else np.bincount(km[k].predict(pca.transform(F["shape"])), minlength=k) / len(F["shape"])
    gH = {k: np.stack([hist(G[s], k) for s in sid[tr]]) for k in km}
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        rng = np.random.default_rng(77 + f); Q = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            Q.append(H.clip_feats(nsl.smooth_clip(x, m, 1.0).astype(np.float32), m))
        qH = {k: np.stack([hist(F, k) for F in Q]) for k in km}
        hi = 1 - np.minimum(qH[64][:, None], gH[64][None]).sum(-1)
        qs, gs = qH[32] > 0.05, gH[32] > 0.05
        jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
        qP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in Q]); gP = np.stack([G[s]["path"].ravel() if G[s] else np.zeros(2 * H.L) for s in sid[tr]])
        pl = ((qP[:, None] - gP[None]) ** 2).sum(-1)
        for a3 in (False, True):
            keep = major[tr] if a3 else np.ones(len(tr), bool); yk = y[tr][keep]; has = np.isin(np.arange(ncls), yk)
            def to_class(Dc):
                out = np.full((Dc.shape[0], ncls), np.inf)
                for j, c in enumerate(yk):
                    out[:, c] = np.minimum(out[:, c], Dc[:, j])
                return out
            Z2 = (zr(np.where(has, to_class(hi[:, keep]), np.nan)) + zr(np.where(has, to_class(jc[:, keep]), np.nan))) / 2
            Z1 = zr(np.where(has, to_class(pl[:, keep]), np.nan))
            for dw in DWS:
                Ss = [dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"][keep], yk, ncls, d[:, keep], dw) for z in Z]
                for wn, wt in WTS.items():
                    S0 = sum(w * s_ for w, s_ in zip(wt, Ss)) / sum(wt); sd0 = np.std(S0[:, has], 1, keepdims=True)
                    for l2 in A2L:
                        for l1 in A1L:
                            S = S0 - (l2 * Z2 + l1 * Z1) * sd0; S[:, ~has] = -np.inf
                            res.setdefault((qn, a3, dw, wn, l2, l1), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"]); PRED[(f, qn, a3, wn, l2, l1)] = (list(S.argmax(1)), truth)
    print(f"fold {f} done", flush=True)
import collections
SET = {"X28": ("2:3:3", 1, 0), "X31": ("1:1:2", 2, 2), "X32": ("0:1:1", 2, 0), "X29": ("2:3:3", 1, 2)}
def vote(names, f, qn):
    P = [PRED[(f, qn, True) + SET[n]][0] for n in names]; truth = PRED[(f, qn, True) + SET[names[0]]][1]; out = []
    for i in range(len(truth)):
        c = collections.Counter(p[i] for p in P); top, k = c.most_common(1)[0]
        out.append(top if k >= 2 else P[0][i])  # no majority -> first (best) candidate
    return nsl.score_t2([sign_list[i] for i in out], truth)["t2"], sum(len(set(p[i] for p in P)) > 1 for i in range(len(truth)))
for qn in ("clean", "yaw"):
    print(f"== {qn} queries")
    for n in SET:
        print(f"  {n:22s} {np.mean([nsl.score_t2([sign_list[i] for i in PRED[(f, qn, True) + SET[n]][0]], PRED[(f, qn, True) + SET[n]][1])['t2'] for f in range(3)]):.4f}")
    for names in (("X31", "X28", "X32"), ("X28", "X31", "X32"), ("X31", "X29", "X32")):
        v = [vote(names, f, qn) for f in range(3)]
        print(f"  VOTE {'+'.join(names):17s} {np.mean([a for a, _ in v]):.4f} folds {[round(a, 3) for a, _ in v]}  (queries with disagreement {[b for _, b in v]})")
