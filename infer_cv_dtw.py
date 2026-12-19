"""19 Dec (Mac research): cache per-fold DTW matrices for infer_cv.py (same folds/corruption as signer_cv.py).
usage: python infer_cv_dtw.py OUTDIR KIND   KIND in spread|base|palm   (aggregates only, NDA)"""
import sys, os, time
import numpy as np
import dtw_t2
import nsl

out, kind = sys.argv[1], sys.argv[2]
KW = {"spread": dict(palm=2.0, elbow=False, spread=True), "base": dict(palm=0.0, elbow=True, spread=False),
      "palm": dict(palm=2.0, elbow=False, spread=False)}[kind]
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
sid, y = t2.sequence_id.astype(int).values, t2.sign.map(sign_index).values
repeated = [g.index.values for _, g in t2.groupby("sign") if len(g) >= 2]
for f in range(5):
    t0 = time.time()
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated}))
    tr = np.setdiff1d(np.arange(len(t2)), va)
    srng = np.random.default_rng(12345 + f)
    qc = {s: nsl.pose_corrupt(*cache[s], srng) for s in sid[va]}
    q = {s: nsl.trim_idle(*qc[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    d = dtw_t2.dtw_distances(q, sid[va], sid[tr], palm=KW["palm"], elbow=KW["elbow"], spread=KW["spread"])
    np.save(f"{out}/d_{kind}_f{f}.npy", d.astype(np.float32))
    if kind == "spread":
        # query-vs-query DTW (gallery-std normalisation approximated by query std; used only for k-reciprocal)
        dqq = dtw_t2.dtw_distances(q, sid[va], sid[va], **KW)
        np.save(f"{out}/dqq_f{f}.npy", dqq.astype(np.float32))
        np.savez(f"{out}/meta_f{f}.npz", va=va, tr=tr)
    print(f"{kind} fold {f} {d.shape} {time.time()-t0:.0f}s", flush=True)
