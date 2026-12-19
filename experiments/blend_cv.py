"""19 Dec (Mac): X23-vs-X25 T2 blend on rzcv (va_em = z-fixed/clean, va_em_zabs = test z convention). Aggregates only."""
import numpy as np, sys
src = open("fixcv.py").read().split("# ---- T2")[0]; dump = sys.argv[1]; sys.argv = [sys.argv[0], dump, dump]; exec(src)
Z = dict(np.load(dump)); D = dict(np.load("runs/bench_dtw.npz")); res = {}
K = max(int(k[5:].split("_")[0]) for k in Z if k.startswith("va_em")) + 1
for f in range(K):
    frng = np.random.default_rng(f); va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    S1 = dtw_t2.fused_class_scores(Z[f"va_em{f}"], Z[f"tr_em{f}"], y[tr], len(sign_list), D[f"d{f}"], 1.5)
    S0 = dtw_t2.fused_class_scores(Z[f"va_em{f}_zabs"], Z[f"tr_em{f}"], y[tr], len(sign_list), D[f"d{f}"], 1.5)
    for a in (0, 0.25, 0.5, 0.75, 1):
        res.setdefault(a, []).append(nsl.score_t2([sign_list[i] for i in (a * S1 + (1 - a) * S0).argmax(1)], list(t2.sign.values[va]))["t2"])
for a, v in res.items(): print(f"weight on z-fixed (X25) {a:.2f}: T2 {np.mean(v):.4f} folds {[round(x,3) for x in v]}")
