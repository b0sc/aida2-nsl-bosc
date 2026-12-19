"""19 Dec: closed-form linear-algebra fixes on cv-dump embeddings (aggregates only, NDA). From speaker verification (one-shot enrolment,
channel mismatch): NAP = project out the top-k eigen-directions of within-class difference vectors; WCCN = whiten by (S_w + lam I)^-1/2;
both estimated per fold from TRAINING-fold classes with >=2 clips (optionally cross-signer pairs only). CORAL = align query covariance to
the gallery covariance. Scored like shcv_eval (kNN-only w0 and kNN+DTW w2) on each query variant in the dump.
usage: python linalg_cv.py DUMP.npz"""
import os, sys
import numpy as np
dump = sys.argv[1]; sys.argv = [sys.argv[0], dump, dump]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z = dict(np.load(dump)); WK = os.environ["NSL_WORK"]
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
pid = t2.participant_id.values
QV = [("clean", ""), ("shoulder shift", "_shift"), ("camera yaw", "_yaw"), ("test z conv.", "_zabs")]
def unit(A): return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
def within(E, lab, p, cross):
    D = []
    for c in np.unique(lab):
        ix = np.where(lab == c)[0]
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                if not cross or p[ix[a]] != p[ix[b]]: D.append(E[ix[a]] - E[ix[b]])
    D = np.array(D); return D.T @ D / max(len(D), 1), len(D)
def sqrtinv(S):
    w, V = np.linalg.eigh(S); return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
def coral(Q, G, lam=1.0):
    Cq = np.cov(Q.T) + lam * np.eye(Q.shape[1]); Cg = np.cov(G.T) + lam * np.eye(G.shape[1])
    w, V = np.linalg.eigh(Cg); Cg_half = V @ np.diag(np.sqrt(np.maximum(w, 1e-9))) @ V.T
    return (Q - Q.mean(0)) @ sqrtinv(Cq) @ Cg_half + G.mean(0)
res = {}
for f in range(K):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    d = np.load(os.path.join(WK, f"est_d2_{f}.npy")); G0 = Z[f"tr_em{f}"]; mu = G0.mean(0)
    G = unit(G0 - mu); ytr = y[tr]
    Sw_all, n_all = within(G, ytr, pid[tr], False); Sw_x, n_x = within(G, ytr, pid[tr], True)
    if f == 0: print(f"[info] within-class pairs per fold: all {n_all}, cross-signer {n_x}; dim {G.shape[1]}", flush=True)
    ev_all = np.linalg.eigh(Sw_all)[1][:, ::-1]; ev_x = np.linalg.eigh(Sw_x)[1][:, ::-1]
    T = {"baseline": lambda A: A}
    for k in (8, 16, 32, 64):
        U = ev_all[:, :k]; T[f"NAP k{k}"] = (lambda U: lambda A: A - (A @ U) @ U.T)(U)
        U = ev_x[:, :k]; T[f"NAP-x k{k}"] = (lambda U: lambda A: A - (A @ U) @ U.T)(U)
    for lam in (0.01, 0.1, 1.0):
        W = sqrtinv(Sw_all / np.trace(Sw_all) * G.shape[1] + lam * np.eye(G.shape[1])); T[f"WCCN lam{lam}"] = (lambda W: lambda A: A @ W)(W)
    for qn, suf in QV:
        key = f"va_em{f}{suf}"
        if key not in Z: continue
        Q = unit(Z[key] - mu)
        variants = dict(T)
        variants["CORAL"] = None
        for tn, fn in variants.items():
            if tn == "CORAL":
                Qt, Gt = coral(Q, G), G
            else:
                Qt, Gt = fn(Q), fn(G)
            for w in (0, 2):
                S = dtw_t2.fused_class_scores(Qt, Gt, ytr, len(sign_list), d, w)
                res.setdefault((qn, tn, w), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], list(t2.sign.values[va]))["t2"])
    print(f"fold {f} done", flush=True)
for qn, _ in QV:
    rows = {k: v for k, v in res.items() if k[0] == qn}
    if not rows: continue
    base = {w: np.mean(rows[(qn, "baseline", w)]) for w in (0, 2)}
    print(f"\n== queries: {qn}  (baseline w0 {base[0]:.4f}, w2 {base[2]:.4f})")
    for (q, tn, w), v in sorted(rows.items(), key=lambda kv: (kv[0][2], -np.mean(kv[1]))):
        if w == 2 or tn == "baseline" or np.mean(v) > base[0]:
            print(f"  [{'kNN' if w == 0 else 'kNN+DTW'}] {tn:14s} {np.mean(v):.4f} ({np.mean(v) - base[w]:+.4f})  folds {[round(x, 3) for x in v]}")
