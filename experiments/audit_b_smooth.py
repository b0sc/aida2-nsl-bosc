# audit B: how much temporal Gaussian smoothing of TEST clips brings jitter (2nd diff) back to the training level?
# label-free: jitter ratio = median|2nd diff| / median|1st diff| (wrist, face centre), train unsmoothed vs test smoothed
import os, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
D = os.environ["NSL_DATA"]
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d[d.participant_id.map(IX).isin([4, 7, 8])].groupby("participant_id"):
        g = g.sample(min(len(g), 100), random_state=5); rows += [("train", IX[p], pth) for pth in g.path]
rows += [("test", IX[p], pth) for p, pth in zip(te.participant_id, te.path) if IX[p] in (4, 7, 8)]
def stats(z, sig):
    F = z["face"]; fm = np.abs(F).sum((1, 2)) > 0; H = z["right_hand"]; hm = np.abs(H).sum((1, 2)) > 0
    if fm.sum() < 8 or hm.sum() < 8: return None
    fh = np.median(np.abs((F[fm, 13, 1]+F[fm, 14, 1])/2 - (F[fm, 33, 1]+F[fm, 263, 1])/2))
    out = []
    for X, mk in ((F[:, [33, 263, 1, 152], :2].mean(1), fm), (H[:, 0, :2], hm)):
        # smooth only inside runs of consecutive detections (no bleeding across gaps)
        X = X.astype(np.float64) / fh; Y = X.copy(); idx = np.where(mk)[0]
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if sig > 0 and len(run) > 3: Y[run] = gaussian_filter1d(X[run], sig, axis=0, mode="nearest")
        a3 = mk[2:] & mk[1:-1] & mk[:-2]; a2 = mk[1:] & mk[:-1]
        j = np.median(np.linalg.norm(Y[2:]-2*Y[1:-1]+Y[:-2], axis=-1)[a3]); v = np.median(np.linalg.norm(np.diff(Y, axis=0), axis=-1)[a2])
        out += [j, v]
    return out
res = []
for split, sg, pth in rows:
    z = np.load(D+"/"+pth)
    for sig in ([0] if split == "train" else [0, 0.75, 1, 1.5, 2, 3]):
        s = stats(z, sig)
        if s: res.append([split, sg, sig] + s)
df = pd.DataFrame(res, columns=["split", "sg", "sigma", "face_jit", "face_vel", "wr_jit", "wr_vel", ])
df["wr_ratio"] = df.wr_jit / df.wr_vel
pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
print(df.groupby(["sg", "split", "sigma"]).median().to_string())
