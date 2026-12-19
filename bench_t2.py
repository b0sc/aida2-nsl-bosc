"""19 Dec (Mac): T2 decision-level benchmark on the v3-corrupted CV hold-outs (same folds/queries as hubcv.py, baseline 0.1783).
Prints aggregates only (NDA). Caches per-fold DTW distances to runs/bench_dtw.npz.
usage: NSL_DATA=... NSL_WORK=... python bench_t2.py DUMP1.npz[+DUMP2.npz ...]
Methods: embedding geometry (centre/L2, PCA-whiten, within-class whitening=LDA-like, transductive mean alignment),
class scoring (1-NN max, NCM prototype, k-reciprocal Jaccard re-rank), pose-DTW fusion (two-level), coarse prefilter
(hand-usage "prebase" class), decisions (argmax, Hungarian, greedy de-dup, low-confidence collapse to one junk label),
and random baselines."""
import os
import sys
import numpy as np

src = open("fixcv.py").read().split("# ---- T2")[0]
dumps = sys.argv[1].split("+")
sys.argv = [sys.argv[0], dumps[0], dumps[0]]
exec(src)  # nsl, dtw_t2, t2, cache, sid, y, repeated, sign_list
labels = t2.sign.values
NS = len(sign_list)
Zs = [dict(np.load(p)) for p in dumps]
CACHE = "runs/bench_dtw.npz"
dc = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def hand_usage(xyz, m):
    """pose-tracing feature: fraction of frames with left / right hand and both hands."""
    lh, rh = m[:, nsl.LH].any(1), m[:, nsl.RH].any(1)
    return np.array([lh.mean(), rh.mean(), (lh & rh).mean()])


def class_max(sim, glab):
    K = np.full((len(sim), NS), -1e9, np.float32)
    for j, c in enumerate(glab):
        np.maximum(K[:, c], sim[:, j], out=K[:, c])
    return K


def class_mean(sim, glab):
    S = np.zeros((len(sim), NS), np.float32); n = np.zeros(NS)
    np.add.at(S.T, glab, sim.T); np.add.at(n, glab, 1)
    S = S / np.maximum(n, 1)
    S[:, n == 0] = -1e9
    return S


def kreciprocal(qg, gg, k1=20, k2=6, lam=0.3):
    """Zhong et al. 2017 k-reciprocal re-ranking with Jaccard distance; inputs are cosine similarities."""
    nq = len(qg)
    allsim = np.block([[np.full((nq, nq), 0.0), qg], [qg.T, gg]])
    qq = l2_cache["qq"]
    allsim[:nq, :nq] = qq
    dist = 2 - 2 * allsim
    N = len(dist)
    rank = np.argsort(dist, 1)
    V = np.zeros((N, N), np.float32)
    for i in range(N):
        fk = rank[i, :k1 + 1]
        bk = rank[fk, :k1 + 1]
        recip = fk[np.any(bk == i, 1)]
        exp = recip
        for c in recip:
            ck = rank[c, :int(round(k1 / 2)) + 1]
            cb = rank[ck, :int(round(k1 / 2)) + 1]
            crec = ck[np.any(cb == c, 1)]
            if len(np.intersect1d(crec, recip)) > 2 / 3 * len(crec):
                exp = np.append(exp, crec)
        exp = np.unique(exp)
        w = np.exp(-dist[i, exp]); V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(N)])
    Vq, Vg = V[:nq], V[nq:]
    mins = np.stack([np.minimum(Vq[i][None, :], Vg).sum(1) for i in range(nq)])
    jac = 1 - mins / (2 - mins)
    return -(jac * (1 - lam) + dist[:nq, nq:] * lam)


def decide(S, how, rng=None, thr=None):
    p = S.argmax(1)
    if how == "assign":
        from scipy.optimize import linear_sum_assignment
        P = S - S.max(1, keepdims=True)
        r, c = linear_sum_assignment(-P)
        p = np.empty(len(S), int); p[r] = c
    elif how == "dedup":
        order = np.argsort(-S.max(1)); used = set(); p = np.empty(len(S), int)
        for i in order:
            for c in np.argsort(-S[i])[:20]:
                if c not in used:
                    break
            p[i] = c; used.add(c)
    return p


def margin(S):
    t = -np.sort(-S, 1)[:, :2]
    return t[:, 0] - t[:, 1]


def score(p, va, junk=None):
    pl = [sign_list[i] for i in p]
    if junk is not None:
        pl = ["__JUNK__" if j else s for s, j in zip(pl, junk)]
    return nsl.score_t2(pl, list(labels[va]))


res = {}
def add(name, sc):
    res.setdefault(name, []).append(sc)


l2_cache = {}
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    q_ = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    if f"d{f}" not in dc:
        dc[f"d{f}"] = dtw_t2.dtw_distances(q_, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
        np.savez(CACHE, **dc)
    zd = dtw_t2.zrow(dc[f"d{f}"])
    glab = y[tr]
    # embeddings: per-dump similarity matrices under several geometries
    geo = {}
    for z in Zs:
        eq, eg = z[f"va_em{f}"], z[f"tr_em{f}"]
        mu = eg.mean(0, keepdims=True)
        variants = {"center": (l2(eq - mu), l2(eg - mu)),
                    "transmean": (l2(eq - eq.mean(0, keepdims=True)), l2(eg - mu))}
        # PCA whitening on gallery
        U, s, Vt = np.linalg.svd(eg - mu, full_matrices=False)
        for k in (64, 128):
            W = Vt[:k].T / (s[:k] / np.sqrt(len(eg)) + 1e-3)
            variants[f"pcaw{k}"] = (l2((eq - mu) @ W), l2((eg - mu) @ W))
        # within-class whitening (LDA-like): covariance of gallery clips around their class means (repeated classes)
        gc = l2(eg - mu); cm = np.zeros((NS, gc.shape[1])); n = np.zeros(NS)
        np.add.at(cm, glab, gc); np.add.at(n, glab, 1)
        rep = n[glab] >= 2
        R = gc[rep] - (cm / np.maximum(n, 1)[:, None])[glab[rep]]
        Sw = R.T @ R / len(R)
        for a in (0.5, 1.0):
            ev, E = np.linalg.eigh(Sw + a * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
            W = E / np.sqrt(ev)
            variants[f"wccn{a}"] = (l2(l2(eq - mu) @ W), l2(gc @ W))
        for k, (q, g) in variants.items():
            geo.setdefault(k, []).append((q, g))
    sims = {k: np.mean([q @ g.T for q, g in v], 0) for k, v in geo.items()}
    qs, gs = geo["center"][0]
    l2_cache["qq"] = np.mean([q @ q.T for q, _ in geo["center"]], 0)
    gg = np.mean([g @ g.T for _, g in geo["center"]], 0)
    # concatenated-embedding kNN (linear algebra: one joint space instead of score averaging)
    qcat = l2(np.hstack([q for q, _ in geo["center"]])); gcat = l2(np.hstack([g for _, g in geo["center"]]))
    sims["concat"] = qcat @ gcat.T
    # k-reciprocal Jaccard
    sims["kreci"] = kreciprocal(sims["center"], gg)
    sims["kreci_l6"] = kreciprocal(sims["center"], gg, lam=0.6); sims["kreci_l8"] = kreciprocal(sims["center"], gg, lam=0.8); sims["kreci_k10"] = kreciprocal(sims["center"], gg, k1=10, k2=3, lam=0.6)
    # prebase (coarse) class: hand-usage compatibility penalty from pose-tracing
    hq = np.stack([hand_usage(*qc[s]) for s in sid[va]]); hg = np.stack([hand_usage(*cache[s]) for s in sid[tr]])
    hpen = np.abs(hq[:, None, 2] - hg[None, :, 2])  # both-hands fraction is robust to the left-hand dropout
    # ---- scoring variants
    for name, S in sims.items():
        for w in (0, 2):
            sim = dtw_t2.zrow(S) - w * zd
            add(f"{name:10s} max  w{w}", score(class_max(sim, glab).argmax(1), va)["t2"])
            if name == "center":
                add(f"{name:10s} ncm  w{w}", score(class_mean(sim, glab).argmax(1), va)["t2"])
                add(f"{name:10s} max+ncm w{w}", score((class_max(sim, glab) + 0.5 * np.maximum(class_mean(sim, glab), -50)).argmax(1), va)["t2"])
    base = dtw_t2.zrow(sims["center"]) - 2 * zd
    for b in (0.5, 1, 2):
        add(f"prebase hand-pen b{b} w2", score(class_max(base - b * dtw_t2.zrow(hpen), glab).argmax(1), va)["t2"])
    add("DTW only (pose tracing)", score(class_max(-zd, glab).argmax(1), va)["t2"])
    # ---- decisions on the baseline score
    K = class_max(base, glab); K[K < -1e8] = base.min() - 1
    P = nsl.softmax_np(K, 1.0)
    for how in ("argmax", "assign", "dedup"):
        add(f"decide {how}", score(decide(K, how), va)["t2"])
    mg, top = margin(K), K.max(1)
    p0 = K.argmax(1)
    corr = p0 == y[va]
    print('BOTTOMACC ' + ' '.join(f'{q}:{corr[top < np.quantile(top, q)].mean():.3f}' for q in (0.1,0.2,0.3,0.4,0.5,0.6)), flush=True)
    print('NONREF wrong-pred labels outside reference: %.3f' % np.mean([p not in set(y[va]) for p in p0[~corr]]), flush=True)
    print(f"fold {f}: n {len(va)} acc {corr.mean():.3f}; margin AUC-ish: mean margin correct {mg[corr].mean():.3f} wrong {mg[~corr].mean():.3f}", flush=True)
    for q in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        for nm, conf in (("margin", mg), ("top", top)):
            junk = conf < np.quantile(conf, q)
            add(f"collapse {nm} bottom {int(q*100)}%", score(p0, va, junk)["t2"])
    # oracle bound for collapse: junk exactly the wrong ones
    add("collapse ORACLE (all wrong->junk)", score(p0, va, ~corr)["t2"])
    # random baselines
    rng = np.random.default_rng(f)
    add("random uniform over gallery classes", score(rng.choice(np.unique(glab), len(va)), va)["t2"])
    cnt = np.bincount(glab, minlength=NS).astype(float)
    add("random prior-weighted", score(rng.choice(NS, len(va), p=cnt / cnt.sum()), va)["t2"])
    add("random over gallery classes with >=2 clips", score(rng.choice(np.where(cnt >= 2)[0], len(va)), va)["t2"])
    print(f"fold {f} done", flush=True)

print(f"## dumps: {len(Zs)}")
for k, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"{k:42s} {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
