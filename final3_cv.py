"""19 Dec: X28 vs X33 vs X34 T2 settings in ONE consistent CV (same folds, jitter, yaw). Aggregates only.
X28: weights 2:3:3, codebook lam 1 (no rotation), curve 0.  X33: 1:1:2, codebook lam 2, curve 2.  X34: X33 with palm-frame codebook.
(Extra models of X31/X33 have no CV dumps: model groups are represented by the yawaug 0/25/40 dumps.)
usage: python final3_cv.py DUMP0 DUMP25 DUMP40"""
import os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
P = sys.argv[1:4]; sys.argv = [sys.argv[0], P[0], P[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
import hand_sig as H
Z = [dict(np.load(p)) for p in P]; WK = os.environ["NSL_WORK"]
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x
def zr(D):
    D = np.where(np.isfinite(D), D, np.nan); return np.nan_to_num((D - np.nanmean(D, 1, keepdims=True)) / (np.nanstd(D, 1, keepdims=True) + 1e-6), nan=0.0)
SET = {"X28": ((2, 3, 3), 1, 0, "none"), "X33": ((1, 1, 2), 2, 2, "none"), "X34": ((1, 1, 2), 2, 2, "palm")}
G = {r: {s: H.clip_feats(*cache[s], rot=r) for s in sid} for r in ("none", "palm")}
major = t2.participant_id.map(t2.participant_id.value_counts()).values >= 50
ncls = len(sign_list); res = {}; PR = {}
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
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        rng = np.random.default_rng(77 + f); QX = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            QX.append((nsl.smooth_clip(x, m, 1.0).astype(np.float32), m))
        Ss = [dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"][keep], yk, ncls, d[:, keep], 1) for z in Z]
        terms = {}
        for rot in ("none", "palm"):
            GF = [G[rot][sid[i]] for i in gi]; QF = [H.clip_feats(x, m, rot=rot) for x, m in QX]
            fr = np.concatenate([F["shape"][::3] for F in GF if F is not None]); pca = PCA(16, random_state=0).fit(fr)
            km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
            hist = lambda F, k: np.full(k, 1.0 / k) if F is None else np.bincount(km[k].predict(pca.transform(F["shape"])), minlength=k) / len(F["shape"])
            gH = {k: np.stack([hist(F, k) for F in GF]) for k in km}; qH = {k: np.stack([hist(F, k) for F in QF]) for k in km}
            qs, gs = qH[32] > 0.05, gH[32] > 0.05
            jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
            terms[rot] = (Zc(1 - np.minimum(qH[64][:, None], gH[64][None]).sum(-1)) + Zc(jc)) / 2
            if rot == "none":
                qP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in QF]); gP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in GF])
                Z1 = Zc(((qP[:, None] - gP[None]) ** 2).sum(-1))
        for nm, (wt, l2, l1, rot) in SET.items():
            S0 = sum(w * s_ for w, s_ in zip(wt, Ss)) / sum(wt); S = S0 - (l2 * terms[rot] + l1 * Z1) * np.std(S0[:, has], 1, keepdims=True); S[:, ~has] = -np.inf
            p = [sign_list[i] for i in S.argmax(1)]; PR[(f, qn, nm)] = (p, truth)
            res.setdefault((qn, nm), []).append(nsl.score_t2(p, truth)["t2"])
    print(f"fold {f} done", flush=True)
# paired bootstrap over hold-out queries (all folds pooled): P(setting beats X28)
brng = np.random.default_rng(0)
for qn in ("clean", "yaw"):
    print(f"== {qn} queries")
    for nm in SET:
        print(f"  {nm}: T2 {np.mean(res[(qn, nm)]):.4f} folds {[round(x, 3) for x in res[(qn, nm)]]}")
    for nm in ("X33", "X34"):
        wins = []
        for _ in range(300):
            a = b = 0.0
            for f in range(3):
                pa, t = PR[(f, qn, nm)]; pb, _ = PR[(f, qn, "X28")]; ix = brng.integers(0, len(t), len(t))
                a += nsl.score_t2([pa[i] for i in ix], [t[i] for i in ix])["t2"]; b += nsl.score_t2([pb[i] for i in ix], [t[i] for i in ix])["t2"]
            wins.append(a > b)
        print(f"  P({nm} > X28) = {np.mean(wins):.2f}")
