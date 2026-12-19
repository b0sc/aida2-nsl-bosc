"""19 Dec: hand rotation normalisation (none/2d/palm) x codeword assignment (hard/soft+null) for the A2 PCA-hist+Jaccard re-rank,
on the X31 T2 setting (ryaw 0/25/40 dumps 1:1:2, DTW 1, A3 gallery, curve lam 2). Clean and camera-yaw queries. Aggregates only.
usage: python rotsoft_cv.py DUMP0 DUMP25 DUMP40"""
import os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
P = sys.argv[1:4]; sys.argv = [sys.argv[0], P[0], P[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
import hand_sig as H
Z = [dict(np.load(p)) for p in P]; WK = os.environ["NSL_WORK"]; WT = (1, 1, 2)
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x
def zr(D):
    D = np.where(np.isfinite(D), D, np.nan); return np.nan_to_num((D - np.nanmean(D, 1, keepdims=True)) / (np.nanstd(D, 1, keepdims=True) + 1e-6), nan=0.0)
ROTS = ("none", "2d", "palm"); G = {r: {s: H.clip_feats(*cache[s], rot=r) for s in sid} for r in ROTS}
major = t2.participant_id.map(t2.participant_id.value_counts()).values >= 50
ncls = len(sign_list); res = {}; LAMS = (0, 1, 2, 3, 4)
for f in range(3):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    keep = major[tr]; yk = y[tr][keep]; has = np.isin(np.arange(ncls), yk)
    def to_class(Dc):
        out = np.full((Dc.shape[0], ncls), np.inf)
        for j, c in enumerate(yk):
            out[:, c] = np.minimum(out[:, c], Dc[:, j])
        return out
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        rng = np.random.default_rng(77 + f); QX = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            QX.append((nsl.smooth_clip(x, m, 1.0).astype(np.float32), m))
        S0 = sum(w * dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"][keep], yk, ncls, d[:, keep], 1) for w, z in zip(WT, Z)) / sum(WT)
        sd0 = np.std(S0[:, has], 1, keepdims=True)
        Qn = [H.clip_feats(x, m) for x, m in QX]
        qP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in Qn]); gP = np.stack([G["none"][s]["path"].ravel() if G["none"][s] else np.zeros(2 * H.L) for s in sid[tr][keep]])
        Z1 = zr(np.where(has, to_class(((qP[:, None] - gP[None]) ** 2).sum(-1)), np.nan))
        for rot in ROTS:
            GF = [G[rot][s] for s in sid[tr][keep]]; QF = [H.clip_feats(x, m, rot=rot) for x, m in QX]
            fr = np.concatenate([F["shape"][::3] for F in GF if F is not None]); pca = PCA(16, random_state=0).fit(fr)
            km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
            nd = {k: np.quantile(((pca.transform(fr)[:, None] - km[k].cluster_centers_[None]) ** 2).sum(-1).min(1), 0.9) for k in km}
            tau = {k: np.median(((pca.transform(fr)[:, None] - km[k].cluster_centers_[None]) ** 2).sum(-1).min(1)) for k in km}
            for soft in (False, True):
                def hist(F, k):
                    if F is None:
                        return np.full(k, 1.0 / k)
                    Zp = pca.transform(F["shape"])
                    return H.soft_hist(Zp, km[k].cluster_centers_, k, tau[k], nd[k]) if soft else np.bincount(km[k].predict(Zp), minlength=k) / len(Zp)
                gH = {k: np.stack([hist(F, k) for F in GF]) for k in km}; qH = {k: np.stack([hist(F, k) for F in QF]) for k in km}
                hi = 1 - np.minimum(qH[64][:, None], gH[64][None]).sum(-1)
                if soft:  # weighted Jaccard (Ruzicka) on soft histograms
                    jc = 1 - np.minimum(qH[32][:, None], gH[32][None]).sum(-1) / np.maximum(np.maximum(qH[32][:, None], gH[32][None]).sum(-1), 1e-9)
                else:
                    qs, gs = qH[32] > 0.05, gH[32] > 0.05
                    jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
                Z2 = (zr(np.where(has, to_class(hi), np.nan)) + zr(np.where(has, to_class(jc), np.nan))) / 2
                for lam in LAMS:
                    S = S0 - (lam * Z2 + 2 * Z1) * sd0; S[:, ~has] = -np.inf
                    res.setdefault((qn, rot, soft, lam), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"fold {f} done", flush=True)
for qn in ("clean", "yaw"):
    print(f"== {qn} queries (X31 setting; PCA/Jaccard weight sweep; lam 0 = no codebook term)")
    for rot in ROTS:
        for soft in (False, True):
            print(f"  rot {rot:5s} {'soft+null' if soft else 'hard     '} " + "  ".join(f"{l}: {np.mean(res[(qn, rot, soft, l)]):.4f}" for l in LAMS) + f"   folds@2 {[round(x, 3) for x in res[(qn, rot, soft, 2)]]}")
