"""19 Dec: CV of hand-curve / PCA-codeword-Jaccard / cluster-gate re-rank on top of kNN+DTW (aggregates only, NDA).
Queries get test-like jitter + smooth sigma 1 (as the pipeline), optionally yaw_view 20-37 deg with the yawed dump embeddings.
usage: python handsig_cv.py CLEAN_DUMP YAW_DUMP"""
import os, sys, json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
A, B = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], A, A]
exec(open("fixcv.py").read().split("# ---- T2")[0])
import hand_sig as H
ZA, ZB = dict(np.load(A)), dict(np.load(B)); WK = os.environ["NSL_WORK"]
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
def jit(x, m, rng):
    x = x.astype(np.float32) + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0; return x
G = {s: H.clip_feats(*cache[s]) for s in sid}
print("gallery feats missing", sum(v is None for v in G.values()), flush=True)
LAMS = (0, 1, 2, 3, 4, 6); res = {}; plotd = {}
def zrow(D):
    D = np.where(np.isfinite(D), D, np.nan); mu = np.nanmean(D, 1, keepdims=True); sd = np.nanstd(D, 1, keepdims=True) + 1e-6
    return np.nan_to_num((D - mu) / sd, nan=0.0)
for f in range(3):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); truth = list(t2.sign.values[va])
    # PCA + codebook on train-fold frames only
    fr = np.concatenate([G[s]["shape"][::3] for s in sid[tr] if G[s] is not None])
    pca = PCA(16, random_state=0).fit(fr); plotd.setdefault("evr", pca.explained_variance_ratio_.tolist())
    km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (16, 32, 64)}
    def hist(F, k):
        if F is None:
            return np.full(k, 1.0 / k)
        c = km[k].predict(pca.transform(F["shape"])); return np.bincount(c, minlength=k) / len(c)
    gH = {k: np.stack([hist(G[s], k) for s in sid[tr]]) for k in km}
    gP = np.stack([G[s]["path"].ravel() if G[s] else np.zeros(2 * H.L) for s in sid[tr]])
    gR = np.stack([np.r_[G[s]["dirh"], G[s]["spd"] / 4] if G[s] else np.zeros(8 + H.L) for s in sid[tr]])
    # C: cluster gallery clips on [mean location + k32 handshape hist]
    gC = np.c_[gP.reshape(len(tr), H.L, 2).mean(1) * 2, gH[32]]; kc = MiniBatchKMeans(24, random_state=0, n_init=3).fit(gC)
    ncls = len(sign_list); ytr = y[tr]
    def to_class(Dclip):  # clip distance -> class distance (min over class clips); classes without gallery = nan
        Dc = np.full((Dclip.shape[0], ncls), np.inf)
        for j, c in enumerate(ytr):
            Dc[:, c] = np.minimum(Dc[:, c], Dclip[:, j])
        return Dc
    for qn, Z, suf in (("clean+jit", ZA, ""), ("yaw+jit", ZB, "_yaw")):
        rng = np.random.default_rng(77 + f); Q = []
        for s in sid[va]:
            x, m = cache[s]; x = jit(x, m, rng)
            if suf:
                x = nsl.yaw_view(x, m, float(rng.choice([-1, 1]) * rng.uniform(20, 37)))
            x = nsl.smooth_clip(x, m, 1.0).astype(np.float32); Q.append(H.clip_feats(x, m))
        qH = {k: np.stack([hist(F, k) for F in Q]) for k in km}
        qP = np.stack([F["path"].ravel() if F else np.zeros(2 * H.L) for F in Q])
        qR = np.stack([np.r_[F["dirh"], F["spd"] / 4] if F else np.zeros(8 + H.L) for F in Q])
        if f == 0:
            plotd.setdefault("usage", {})[qn] = [qH[32].mean(0).tolist(), gH[32].mean(0).tolist()]
        sig = {"A path L2": ((qP[:, None] - gP[None]) ** 2).sum(-1),
               "A dir+speed": ((qR[:, None] - gR[None]) ** 2).sum(-1)}
        for k in km:
            mn = np.minimum(qH[k][:, None], gH[k][None]).sum(-1)
            sig[f"B hist-int k{k}"] = 1 - mn
            qs, gs = qH[k] > 0.05, gH[k] > 0.05
            sig[f"B jaccard k{k}"] = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
        qc = kc.predict(np.c_[qP.reshape(len(va), H.L, 2).mean(1) * 2, qH[32]]); sig["C cluster gate"] = (qc[:, None] != kc.labels_[None]).astype(float)
        mu = Z[f"tr_em{f}"].mean(0); un = lambda E: (E - mu) / (np.linalg.norm(E - mu, axis=1, keepdims=True) + 1e-9)
        S0 = dtw_t2.fused_class_scores(un(Z[f"va_em{f}{suf}"]), un(Z[f"tr_em{f}"]), ytr, ncls, d, 2)
        has = np.isin(np.arange(ncls), ytr)
        Zs = {k: zrow(np.where(has, to_class(sig[k]), np.nan)) for k in ("A path L2", "B hist-int k64", "B jaccard k32")}
        combos = {"1 curve (path)": Zs["A path L2"], "2 PCA hist + jaccard": (Zs["B hist-int k64"] + Zs["B jaccard k32"]) / 2,
                  "4 curve + PCA + jaccard": (Zs["A path L2"] + Zs["B hist-int k64"] + Zs["B jaccard k32"]) / 3}
        for nm, Zc in combos.items():
            for lam in LAMS:
                S = S0 - lam * Zc * np.std(S0[:, has], 1, keepdims=True)
                S[:, ~has] = -np.inf
                res.setdefault((qn, nm, lam), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"fold {f} done", flush=True)
out = {}
for qn in ("clean+jit", "yaw+jit"):
    print(f"== {qn}")
    for nm in sorted({k[1] for k in res}):
        r = [np.mean(res[(qn, nm, l)]) for l in LAMS]; out[f"{qn}|{nm}"] = r
        best = int(np.argmax(r))
        print(f"  {nm:18s} " + " ".join(f"{l}:{v:.4f}" for l, v in zip(LAMS, r)) + f"  | best lam {LAMS[best]} folds {[round(v, 3) for v in res[(qn, nm, LAMS[best])]]} base {[round(v, 3) for v in res[(qn, nm, 0)]]}")
plotd["sweep"] = out; plotd["lams"] = LAMS
json.dump(plotd, open("runs/handsig_combo_plot.json", "w"))
