"""19 Dec (Mac research): gallery x gallery DTW (spread kind) per fold for infer_cv.py hubness/k-reciprocal banks."""
import sys, time
import numpy as np
import dtw_t2
import nsl

out = sys.argv[1]
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
sid = t2.sequence_id.astype(int).values
for f in range(5):
    t0 = time.time()
    tr = np.load(f"{out}/meta_f{f}.npz")["tr"]
    q = {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
    d = dtw_t2.dtw_distances(q, sid[tr], sid[tr], palm=2.0, elbow=False, spread=True)
    np.save(f"{out}/dgg_f{f}.npy", d.astype(np.float32))
    print(f"gg fold {f} {d.shape} {time.time()-t0:.0f}s", flush=True)
