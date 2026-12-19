# Aggregate-only: is the test landmark noise white (per-frame detection noise) or structured, is the frame rate the same,
# and how much temporal smoothing makes test noise match train. No per-clip output.
import numpy as np, pandas as pd, nsl
from scipy.ndimage import gaussian_filter1d
rng = np.random.default_rng(0)
t1, t2, test, *_, cache = nsl.setup()
pids = sorted(set(map(str, pd.concat([t1.participant_id, t2.participant_id, test.participant_id])))); S = {p: i for i, p in enumerate(pids)}
G = [("rec", 4, t2, "train"), ("rec", 4, test[test.task_type == "recognition"], "test"), ("rec", 8, t2, "train"), ("rec", 8, test[test.task_type == "recognition"], "test"),
     ("tra", 7, t1, "train"), ("tra", 7, test[test.task_type == "translation"], "test")]
TIPS = [o + t for o in (7, 28) for t in (4, 8, 12, 16, 20)]
def fh_of(x, m):
    fm = m[:, 49:77].all(1); F = x[fm][:, 49:77]
    return np.median(np.linalg.norm(F[:, 20:24, :2].mean(1) - F[:, :20, :2].mean(1), axis=1)) if fm.sum() > 2 else np.nan
def sf(P, ok, k):  # structure function: mean |P[t+k]-P[t]| over valid pairs
    j = np.where(ok[:-k] & ok[k:])[0]
    return np.mean(np.linalg.norm(P[j + k] - P[j], axis=-1)) if len(j) > 3 else np.nan
def stats(x, m, sig):
    x = x.astype(np.float32); fh = fh_of(x, m); r = {}
    if not np.isfinite(fh): return r
    fm = m[:, 49:77].all(1); F = x[:, 49:77, :2] - x[:, 49:77, :2].mean(1, keepdims=True)  # face SHAPE (translation removed)
    for k in (1, 2, 3, 6): r[f"fD{k}"] = sf(F.reshape(len(x), -1) / fh, fm, k) / np.sqrt(28)
    for o, s in ((7, "L"), (28, "R")):
        pm = m[:, o:o + 21].all(1)
        if pm.sum() < 8: continue
        Hs = x[:, o:o + 21, :2] - x[:, o:o + 1, :2]  # hand SHAPE (wrist removed)
        for k in (1, 2, 3, 6): r[f"h{s}D{k}"] = sf(Hs.reshape(len(x), -1) / fh, pm, k) / np.sqrt(21)
        # smoothed wrist speed (sigma on runs) and path length
        W = x[:, o, :2].copy(); idx = np.where(pm)[0]
        if sig: W[idx] = gaussian_filter1d(W[idx], sig, axis=0, mode="nearest")
        r[f"v{s}"] = sf(W / fh, pm, 1)
        # fingertip acc after smoothing
        P = x[:, o + 4:o + 21:4, :2].copy()
        if sig: P[idx] = gaussian_filter1d(P[idx], sig, axis=0, mode="nearest")
        j = np.where(pm[:-2] & pm[1:-1] & pm[2:])[0]
        if len(j) > 3:
            a = np.linalg.norm(P[j] - 2 * P[j + 1] + P[j + 2], axis=-1).mean(1) / fh
            r[f"acc{s}"] = np.median(a); r[f"sacc{s}"] = np.quantile(a, 0.25)
    hp = m[:, 7:49].any(1); on = np.where(hp)[0]
    r["T"] = len(x); r["handspan"] = (on[-1] - on[0] + 1) if len(on) else 0
    return r
out = []
for task, s, df, split in G:
    ids = df.sequence_id[df.participant_id.astype(str) == pids[s]].astype(int).values
    if len(ids) > 300: ids = rng.choice(ids, 300, replace=False)
    for sig in (0, 1, 1.5, 2):
        D = pd.DataFrame([stats(*cache[int(i)], sig) for i in ids]).median()
        D["task"], D["signer"], D["split"], D["sigma"], D["n"] = task, s, split, sig, len(ids); out.append(D)
R = pd.DataFrame(out).set_index(["task", "signer", "split", "sigma"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("structure functions (sigma=0 rows), per landmark, face-height units")
print(R.xs(0, level="sigma")[["n", "T", "handspan", "fD1", "fD2", "fD3", "fD6", "hLD1", "hLD2", "hLD6", "hRD1", "hRD2", "hRD6"]].round(4).to_string())
print("\nwrist speed / fingertip acc vs smoothing sigma (applied to that split)")
print(R[["vL", "vR", "accL", "accR", "saccL", "saccR"]].round(4).to_string())
