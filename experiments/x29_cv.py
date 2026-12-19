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
WTS = {'2:3:3': (2, 3, 3), '1:1:2': (1, 1, 2), '1:0:3': (1, 0, 3), '0:1:1': (0, 1, 1)}; DWS = (0.75, 1, 1.5); A2L = (0, 1, 2); A1L = (0, 2, 4)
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
                            res.setdefault((qn, a3, dw, wn, l2, l1), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"fold {f} done", flush=True)
keys = sorted({k[1:] for k in res})
rows = []
for k in keys:
    c, w = np.mean(res[("clean",) + k]), np.mean(res[("yaw",) + k])
    rows.append((0.3 * c + 0.7 * w, c, w, k, res[("clean",) + k], res[("yaw",) + k]))
rows.sort(key=lambda r: -r[0])
ref = [r for r in rows if r[3] == (True, 1, "2:3:3", 1, 0)][0]
print(f"X28 setting: mix {ref[0]:.4f} clean {ref[1]:.4f} yaw {ref[2]:.4f}")
print("top 15 by 0.3*clean + 0.7*yaw (test is mostly turned):  (A3, DTW w, std:y25:y40, A2 lam, A1 lam)")
for r in rows[:15]:
    print(f"  {str(r[3]):30s} mix {r[0]:.4f} clean {r[1]:.4f} {[round(x, 3) for x in r[4]]} yaw {r[2]:.4f} {[round(x, 3) for x in r[5]]}")
