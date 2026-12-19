"""Recompute the pose-vs-hand wrist gap from RAW files (pose 15/16 vs hand-model wrists), in shoulder widths; update work/viz_data.pkl."""
import os, pickle, numpy as np, pandas as pd, nsl
t1, t2, test, _ = nsl.load_tables(); f = os.path.join(os.environ["NSL_WORK"], "viz_data.pkl"); D = pickle.load(open(f, "rb"))
def gap(p):
    with np.load(nsl.DATA / p) as a:
        po, lh, rh = a["pose"][..., :2], a["left_hand"][..., :2], a["right_hand"][..., :2]
    pm = np.abs(po).sum((1, 2)) > 0
    if not pm.any(): return np.nan
    w = np.median(np.linalg.norm(po[pm, 11] - po[pm, 12], axis=1)); out = []
    for pj, h in ((15, lh), (16, rh)):
        ok = pm & (np.abs(h).sum((1, 2)) > 0)
        if ok.any(): out.append(np.median(np.linalg.norm(po[ok, pj] - h[ok, 0], axis=1)) / max(w, 1e-3))
    return np.mean(out) if out else np.nan
D["wristgap"] = {"train": np.array([gap(p) for p in pd.concat([t1, t2]).path.sample(300, random_state=0)]), "test": np.array([gap(p) for p in test.path])}
print("median gap train %.3f test %.3f" % (np.nanmedian(D["wristgap"]["train"]), np.nanmedian(D["wristgap"]["test"])))
pickle.dump(D, open(f, "wb"))
