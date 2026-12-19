import json, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = json.load(open(sys.argv[1])); od = sys.argv[2]
ev = np.cumsum(P["evr"]); plt.figure(figsize=(5, 3.2)); plt.plot(range(1, len(ev) + 1), ev, "o-"); plt.xlabel("PCA components (hand shape, 63-d)"); plt.ylabel("cumulative explained variance"); plt.title("Hand-shape PCA (train fold 0)"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{od}/pca_explained_variance.png", dpi=130)
plt.figure(figsize=(7, 3.2)); u = P["usage"]
for i, (k, (q, g)) in enumerate(u.items()):
    if i == 0: plt.bar(np.arange(32) - .2, g, .4, label="gallery (train)")
    plt.bar(np.arange(32) + .2 * (1 if i == 0 else 0) + (0 if i == 0 else .2), q, .2 if i else .4, alpha=.7, label=f"queries: {k}")
plt.xlabel("handshape codeword (k=32)"); plt.ylabel("mean share of frames"); plt.legend(fontsize=7); plt.title("Codeword usage: gallery vs simulated-test queries"); plt.tight_layout(); plt.savefig(f"{od}/codeword_usage.png", dpi=130)
L = P["lams"]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, qn in zip(ax, ("clean+jit", "yaw+jit")):
    for key, r in P["sweep"].items():
        if key.startswith(qn): a.plot(range(len(L) - 1), r[:-1], "o-", ms=3, label=key.split("|")[1])
    a.set_xticks(range(len(L) - 1)); a.set_xticklabels(L[:-1]); a.set_xlabel("lambda"); a.set_title(f"T2 CV, {qn} queries"); a.grid(alpha=.3)
ax[0].set_ylabel("T2 score (kNN+DTW + lambda*signal)"); ax[1].legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{od}/lambda_sweep.png", dpi=130)
