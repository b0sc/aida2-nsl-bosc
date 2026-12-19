"""19 Dec: research approaches on top of the X34 T2 setting (X31 weights 1:1:2, DTW 1, A3, curve 2, palm-frame codebook lam 2):
location codebook (k 24, hist-int), temporal-pyramid handshape histograms (start/mid/end), signer-balanced codebook. Aggregates only.
usage: python ext_cv.py DUMP0 DUMP25 DUMP40"""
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
G = {s: H.clip_feats(*cache[s], rot="palm") for s in sid}; GL = {s: H.loc_frames(*cache[s]) for s in sid}
pid = t2.participant_id.values
major = t2.participant_id.map(t2.participant_id.value_counts()).values >= 50
ncls = len(sign_list); res = {}; LAMS = (0, 1, 2, 3)
def hint(q, g): return 1 - np.minimum(q[:, None], g[None]).sum(-1)
for f in range(3):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    keep = major[tr]; gi = tr[keep]; yk = y[gi]; has = np.isin(np.arange(ncls), yk)
    def to_class(Dc):
        out = np.full((Dc.shape[0], ncls), np.inf)
        for j, c in enumerate(yk):
            out[:, c] = np.minimum(out[:, c], Dc[:, j])
        return out
    Zc = lambda D: zr(np.where(has, to_class(D), np.nan))
    GF = [G[sid[i]] for i in gi]; GLF = [GL[sid[i]] for i in gi]
    # codebooks: standard (frames ::3) and signer-balanced (<= 400 frames per signer)
    def fit(balanced):
        rng = np.random.default_rng(5); parts = {}
        for i, F in zip(gi, GF):
            if F is not None:
                parts.setdefault(pid[i], []).append(F["shape"][::3])
        if balanced:
            fr = np.concatenate([np.concatenate(v)[rng.permutation(sum(len(a) for a in v))[:400]] for v in parts.values()])
        else:
            fr = np.concatenate([a for v in parts.values() for a in v])
        pca = PCA(16, random_state=0).fit(fr); return pca, {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
    CB = {b: fit(b) for b in (False, True)}
    lfr = np.concatenate([L[::3] for L in GLF if L is not None]); kl = MiniBatchKMeans(24, random_state=0, n_init=3, batch_size=4096).fit(lfr)
    def lhist(L): return np.full(24, 1 / 24) if L is None else np.bincount(kl.predict(L), minlength=24) / len(L)
    gLH = np.stack([lhist(L) for L in GLF])
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        rng = np.random.default_rng(77 + f); QX = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            QX.append((nsl.smooth_clip(x, m, 1.0).astype(np.float32), m))
        QF = [H.clip_feats(x, m, rot="palm") for x, m in QX]; QL = [H.loc_frames(x, m) for x, m in QX]
        S0 = sum(w * dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"][keep], yk, ncls, d[:, keep], 1) for w, z in zip(WT, Z)) / sum(WT)
        sd0 = np.std(S0[:, has], 1, keepdims=True)
        qP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in QF]); gP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in GF])
        Z1 = Zc(((qP[:, None] - gP[None]) ** 2).sum(-1))
        def codebook_terms(b, pyramid=False):
            pca, km = CB[b]
            def hist(F, k):
                if F is None:
                    return np.full(k * (3 if pyramid else 1), 1.0 / k)
                c = km[k].predict(pca.transform(F["shape"]))
                if not pyramid:
                    return np.bincount(c, minlength=k) / len(c)
                return np.concatenate([np.bincount(p, minlength=k) / max(len(p), 1) / 3 for p in np.array_split(c, 3)])
            gH = {k: np.stack([hist(F, k) for F in GF]) for k in km}; qH = {k: np.stack([hist(F, k) for F in QF]) for k in km}
            qs, gs = qH[32] > (0.05 / (3 if pyramid else 1)), gH[32] > (0.05 / (3 if pyramid else 1))
            jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
            return (Zc(hint(qH[64], gH[64])) + Zc(jc)) / 2
        Z2 = codebook_terms(False); Z2b = codebook_terms(True); Z2p = codebook_terms(False, True)
        ZL = Zc(hint(np.stack([lhist(L) for L in QL]), gLH))
        base = 2 * Z2 + 2 * Z1  # X34 setting
        variants = {"X34 setting": lambda l: base, "+ location codebook": lambda l: base + l * ZL,
                    "pyramid codebook (replaces)": lambda l: 2 * Z1 + l * Z2p, "balanced codebook (replaces)": lambda l: 2 * Z1 + l * Z2b,
                    "+ location + pyramid": lambda l: 2 * Z1 + 2 * Z2p + l * ZL}
        for nm, fn in variants.items():
            for lam in LAMS:
                S = S0 - fn(lam) * sd0; S[:, ~has] = -np.inf
                res.setdefault((qn, nm, lam), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"fold {f} done", flush=True)
for qn in ("clean", "yaw"):
    print(f"== {qn} queries (weight sweep of the new term)")
    for nm in dict.fromkeys(k[1] for k in res):
        print(f"  {nm:30s} " + "  ".join(f"{l}: {np.mean(res[(qn, nm, l)]):.4f}" for l in LAMS) + f"   folds@2 {[round(x, 3) for x in res[(qn, nm, 2)]]}")
