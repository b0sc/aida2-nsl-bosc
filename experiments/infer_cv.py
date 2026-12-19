"""19 Dec (Mac research): INFERENCE-ONLY T2 variants on the X15 fused similarity (signer_cv.py harness, cached DTW).
usage: python infer_cv.py T2DUMP.npz CACHEDIR   (run infer_cv_dtw.py / infer_cv_gg.py first; aggregates only, NDA)"""
import os, sys
import numpy as np
import dtw_t2
import nsl
from dtw_t2 import zrow

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
y = t2.sign.map(sign_index).values
Z = dict(np.load(sys.argv[1]))
C = sys.argv[2]
NS = len(sign_list)
W = 2.0


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def cos_sims(eq, eg, mu):
    return unit(eq - mu) @ unit(eg - mu).T


def class_scores(sim, g_lab, temp=1.0):
    K = np.full((len(sim), NS), -1e9, np.float32)
    for j, c in enumerate(g_lab):
        np.maximum(K[:, c], sim[:, j], out=K[:, c])
    K[K < -1e8] = sim.min() - 1
    return nsl.softmax_np(K, temp)


def topk_mean(x, k, axis):
    return -np.mean(np.partition(-x, k - 1, axis=axis).take(range(k), axis=axis), axis=axis)


def sinkhorn(S, it):
    P = S.copy()
    for _ in range(it):
        P = P / (P.sum(0, keepdims=True) + 1e-12)
        P = P / P.sum(1, keepdims=True)
    return P


def lse(x, axis):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True)))


folds = []
for f in range(5):
    m = np.load(f"{C}/meta_f{f}.npz")
    va, tr = m["va"], m["tr"]
    eq, eg = Z[f"va_em{f}"], Z[f"tr_em{f}"]
    d = {k: np.load(f"{C}/d_{k}_f{f}.npy") for k in ("spread", "base", "palm") if os.path.exists(f"{C}/d_{k}_f{f}.npy")}
    dqq = np.load(f"{C}/dqq_f{f}.npy")
    dgg = np.load(f"{C}/dgg_f{f}.npy") if os.path.exists(f"{C}/dgg_f{f}.npy") else None
    folds.append(dict(va=va, tr=tr, eq=eq, eg=eg, d=d, dqq=dqq, dgg=dgg))

res = {}


def run(name, fn):
    """fn(fold dict) -> predicted class indices"""
    vals = []
    for F in folds:
        p = fn(F)
        vals.append(nsl.score_t2([sign_list[i] for i in p], [sign_list[i] for i in y[F["va"]]])["t2"])
    res[name] = vals
    print(f"{name:45s} {np.mean(vals):.4f} {[round(v, 3) for v in vals]}", flush=True)


def base_sim(F, dist=None, mu=None):
    mu = F["eg"].mean(0, keepdims=True) if mu is None else mu
    return zrow(cos_sims(F["eq"], F["eg"], mu)) - W * zrow(F["d"]["spread"] if dist is None else dist)


def gg_sim(F):
    """fused gallery x gallery similarity (self excluded via -inf on the diagonal)."""
    mu = F["eg"].mean(0, keepdims=True)
    e = cos_sims(F["eg"], F["eg"], mu)
    n = len(e)
    off = ~np.eye(n, dtype=bool)
    def zr(x):
        xm = np.where(off, x, np.nan)
        return (x - np.nanmean(xm, 1, keepdims=True)) / (np.nanstd(xm, 1, keepdims=True) + 1e-6)
    s = zr(e) - W * zr(F["dgg"]) if F["dgg"] is not None else zr(e)
    s[~off] = -np.inf
    return s


def qq_sim(F):
    mu = F["eg"].mean(0, keepdims=True)
    e = cos_sims(F["eq"], F["eq"], mu)
    s = zrow(e) - W * zrow(F["dqq"])
    np.fill_diagonal(s, -np.inf)
    return s


lab = lambda F: y[F["tr"]]
argmax = lambda S: S.argmax(1)
hung = lambda S: nsl.decide(S, True)

# baseline
run("baseline argmax", lambda F: argmax(class_scores(base_sim(F), lab(F))))
run("baseline hungarian", lambda F: hung(class_scores(base_sim(F), lab(F))))

# 5. centring with test statistics
run("centre: query mean (both)", lambda F: argmax(class_scores(base_sim(F, mu=F["eq"].mean(0, keepdims=True)), lab(F))))
def cen_sep(F):
    q, g = F["eq"] - F["eq"].mean(0), F["eg"] - F["eg"].mean(0)
    return argmax(class_scores(zrow(unit(q) @ unit(g).T) - W * zrow(F["d"]["spread"]), lab(F)))
run("centre: q by q-mean, g by g-mean", cen_sep)
run("centre: mean of q+g", lambda F: argmax(class_scores(base_sim(F, mu=np.concatenate([F["eq"], F["eg"]]).mean(0, keepdims=True)), lab(F))))

# 6. multi-view DTW
if all(len(F["d"]) == 3 for F in folds):
    for name, ks in (("mv: base+palm+spread", ("base", "palm", "spread")), ("mv: base+spread", ("base", "spread")),
                     ("mv: palm+spread", ("palm", "spread")), ("dtw base only", ("base",)), ("dtw palm only", ("palm",))):
        run(name, lambda F, ks=ks: argmax(class_scores(
            zrow(cos_sims(F["eq"], F["eg"], F["eg"].mean(0, keepdims=True))) - W * zrow(np.mean([zrow(F["d"][k]) for k in ks], 0)), lab(F))))
    for w in (2.5, 3.0):
        run(f"mv: all3 w={w}", lambda F, w=w: argmax(class_scores(
            zrow(cos_sims(F["eq"], F["eg"], F["eg"].mean(0, keepdims=True))) - w * zrow(np.mean([zrow(F["d"][k]) for k in ("base", "palm", "spread")], 0)), lab(F))))

# 1. CSLS
for k in (5, 10, 20):
    def csls_t(F, k=k):  # transductive bank = hold-out queries
        s = base_sim(F)
        return argmax(class_scores(2 * s - topk_mean(s, k, 1)[:, None] - topk_mean(s, k, 0)[None, :], lab(F)))
    run(f"CSLS trans k={k}", csls_t)
    def csls_g(F, k=k):  # bank = other gallery clips (fused gg sim)
        s = base_sim(F)
        rg = topk_mean(gg_sim(F), k, 0)
        return argmax(class_scores(2 * s - topk_mean(s, k, 1)[:, None] - rg[None, :], lab(F)))
    run(f"CSLS gallery k={k}", csls_g)
    run(f"CSLS trans k={k} +hung", lambda F, k=k: hung(class_scores(
        2 * base_sim(F) - topk_mean(base_sim(F), k, 1)[:, None] - topk_mean(base_sim(F), k, 0)[None, :], lab(F))))
# half-strength CSLS (only gallery-side hub penalty, weight a)
for a in (0.25, 0.5):
    run(f"hub pen trans k=10 a={a}", lambda F, a=a: argmax(class_scores(base_sim(F) - a * topk_mean(base_sim(F), 10, 0)[None, :], lab(F))))
    run(f"hub pen gallery k=10 a={a}", lambda F, a=a: argmax(class_scores(base_sim(F) - a * topk_mean(gg_sim(F), 10, 0)[None, :], lab(F))))

# 2. inverted softmax / QB-Norm (log-space, rescaled back by T)
for T in (0.05, 0.1, 0.2, 0.5):
    run(f"QBnorm trans T={T}", lambda F, T=T: argmax(class_scores(base_sim(F) - T * lse(base_sim(F) / T, 0), lab(F))))
    def qbg(F, T=T):
        g = gg_sim(F)
        return argmax(class_scores(base_sim(F) - T * lse(g / T, 0), lab(F)))
    run(f"QBnorm gallery T={T}", qbg)

# 3. Sinkhorn vs Hungarian vs argmax
for temp in (1.0, 0.5, 0.25):
    for it in (1, 3, 10):
        run(f"sinkhorn temp={temp} it={it}", lambda F, temp=temp, it=it: argmax(sinkhorn(class_scores(base_sim(F), lab(F), temp), it)))

# 4. k-reciprocal (simplified): q in g's top-k among queries+gallery
for k in (5, 10):
    for lam in (0.1, 0.3, 1.0):
        def krec(F, k=k, lam=lam):
            s = base_sim(F)
            qn = np.argsort(-s, 1)[:, :k]  # q's top-k gallery
            col = np.concatenate([s, gg_sim(F)], 0)  # (nq+ng) x ng : similarity of every node to gallery g
            kth = -np.partition(-col, k - 1, axis=0)[k - 1]  # g's k-th best neighbour score among queries+gallery
            recip = np.zeros_like(s)
            rows = np.arange(len(s))[:, None]
            recip[rows, qn] = (s[rows, qn] >= kth[qn]).astype(np.float32)
            return argmax(class_scores(s + lam * recip, lab(F)))
        run(f"k-recip q+g k={k} lam={lam}", krec)
        def krec_q(F, k=k, lam=lam):  # bank = queries only
            s = base_sim(F)
            qn = np.argsort(-s, 1)[:, :k]
            kth = -np.partition(-s, k - 1, axis=0)[k - 1]
            recip = np.zeros_like(s)
            rows = np.arange(len(s))[:, None]
            recip[rows, qn] = (s[rows, qn] >= kth[qn]).astype(np.float32)
            return argmax(class_scores(s + lam * recip, lab(F)))
        run(f"k-recip queries k={k} lam={lam}", krec_q)

b = np.array(res["baseline argmax"])
print("\nWINS (mean >= +0.01 and >= 4/5 folds improved):")
for n, v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
    v = np.array(v)
    tag = "WIN" if (v.mean() - b.mean() >= 0.01 and (v > b).sum() >= 4) else ""
    print(f"{n:45s} {v.mean():.4f} d={v.mean()-b.mean():+.4f} up={(v>b).sum()}/5 {tag}")
np.save(f"{C}/res.npy", res, allow_pickle=True)
