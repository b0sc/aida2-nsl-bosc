# Aggregate-only: share of clips whose single detected hand sits on the opposite side of the face (handedness-label swap).
import numpy as np, pandas as pd, nsl
t1, t2, test, *_, cache = nsl.setup()
pids = sorted(set(map(str, pd.concat([t1.participant_id, t2.participant_id, test.participant_id]))))
def sw(x, m):
    x = x.astype(np.float32); fm = m[:, 49:77].all(1)
    if fm.sum() < 3: return np.nan, np.nan
    F = x[fm][:, 49:77]; fh = np.median(np.linalg.norm(F[:, 20:24, :2].mean(1) - F[:, :20, :2].mean(1), axis=1)); fc = np.median(F[:, :, 0].mean(1))
    L, R = m[:, 7:28].all(1), m[:, 28:49].all(1)
    oL, oR = L & ~R, R & ~L  # single-hand frames
    wl = (x[oL, 7, 0] - fc) / fh < -0.5; wr = (x[oR, 28, 0] - fc) / fh > 0.5  # wrong-side single hands
    return (wl.mean() if oL.sum() >= 5 else np.nan), (wr.mean() if oR.sum() >= 5 else np.nan)
rng = np.random.default_rng(0)
for name, df in [("train-rec", t2), ("train-tra", t1), ("test-rec", test[test.task_type == "recognition"]), ("test-tra", test[test.task_type == "translation"])]:
    for p, g in df.groupby(df.participant_id.astype(str)):
        ids = g.sequence_id.astype(int).values
        if len(ids) > 300: ids = rng.choice(ids, 300, replace=False)
        A = np.array([sw(*cache[int(i)]) for i in ids])
        fl = np.nanmean(A[:, 0] > 0.5) if np.isfinite(A[:, 0]).any() else np.nan; fr = np.nanmean(A[:, 1] > 0.5) if np.isfinite(A[:, 1]).any() else np.nan
        print(f"{name:10s} signer {pids.index(p)} n={len(ids):4d}  clips with L-only hand mostly on right side: {fl:.3f} (of {np.isfinite(A[:,0]).sum()})   R-only on left side: {fr:.3f} (of {np.isfinite(A[:,1]).sum()})")
