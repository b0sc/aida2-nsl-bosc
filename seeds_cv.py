"""19 Dec: value of extra seeds in the X28 T2 setting: standard group = 1 / 2 / 3 independent standard-recipe CV dumps
(yaw groups fixed: ryaw work1 = yaw25, work2 = yaw40; group weights 4:3:9 as the real X28 file), codebook lam 1, no curve, A3, DTW 1.
Yaw queries use the 2 standard dumps that have _yaw. Aggregates only.
usage: python seeds_cv.py STD1 STD2 STD3 Y25 Y40"""
import os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
P = sys.argv[1:6]; sys.argv = [sys.argv[0], P[0], P[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
import hand_sig as H
Z = [dict(np.load(p)) for p in P]; WK = os.environ["NSL_WORK"]
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x
def zr(D):
    D = np.where(np.isfinite(D), D, np.nan); return np.nan_to_num((D - np.nanmean(D, 1, keepdims=True)) / (np.nanstd(D, 1, keepdims=True) + 1e-6), nan=0.0)
Gf = {s: H.clip_feats(*cache[s]) for s in sid}
major = t2.participant_id.map(t2.participant_id.value_counts()).values >= 50
ncls = len(sign_list); res = {}
STDSETS = {"clean": {"1 std seed": [0], "2 std seeds": [0, 1], "3 std seeds": [0, 1, 2]}, "yaw": {"1 std seed": [0], "2 std seeds": [0, 1]}}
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
    GF = [Gf[sid[i]] for i in gi]
    fr = np.concatenate([F["shape"][::3] for F in GF if F is not None]); pca = PCA(16, random_state=0).fit(fr)
    km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
    hist = lambda F, k: np.full(k, 1.0 / k) if F is None else np.bincount(km[k].predict(pca.transform(F["shape"])), minlength=k) / len(F["shape"])
    gH = {k: np.stack([hist(F, k) for F in GF]) for k in km}
    for qn, suf in (("clean", ""), ("yaw", "_yaw")):
        rng = np.random.default_rng(77 + f); QF = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            QF.append(H.clip_feats(nsl.smooth_clip(x, m, 1.0).astype(np.float32), m))
        qH = {k: np.stack([hist(F, k) for F in QF]) for k in km}
        qs, gs = qH[32] > 0.05, gH[32] > 0.05
        jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
        Z2 = (Zc(1 - np.minimum(qH[64][:, None], gH[64][None]).sum(-1)) + Zc(jc)) / 2
        Ss = [dtw_t2.fused_class_scores(z[f"va_em{f}{suf}"], z[f"tr_em{f}"][keep], yk, ncls, d[:, keep], 1) if (f"va_em{f}{suf}" in z) else None for z in Z]
        for nm, ix in STDSETS[qn].items():
            Sstd = sum(Ss[i] for i in ix) / len(ix)
            S0 = (4 * Sstd + 3 * Ss[3] + 9 * Ss[4]) / 16; S = S0 - Z2 * np.std(S0[:, has], 1, keepdims=True); S[:, ~has] = -np.inf
            res.setdefault((qn, nm), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
for qn in ("clean", "yaw"):
    print(f"== {qn} queries (X28 setting, real 4:3:9 weights)")
    for nm in STDSETS[qn]:
        print(f"  {nm}: T2 {np.mean(res[(qn, nm)]):.4f} folds {[round(x, 3) for x in res[(qn, nm)]]}")
