"""19 Dec: coordinate ranges, aggregates only (NDA). Raw MediaPipe arrays (pose/hands/face, image-normalised) and the cache
(shoulder-normalised), per landmark group x/y/z: 1st / 50th / 99th percentiles and min/max over present points; train vs test."""
import numpy as np, pandas as pd, nsl
t1, t2, te, _ = nsl.load_tables()
tr = pd.concat([t1, t2]).sample(400, random_state=0); tt = te
GR = {"pose (all 33)": ("pose", None), "left hand": ("left_hand", None), "right hand": ("right_hand", None), "face (all)": ("face", None)}
def raw(paths):
    acc = {g: [] for g in GR}
    for p in paths:
        with np.load(nsl.DATA / p) as a:
            for g, (k, _) in GR.items():
                v = a[k][..., :3].reshape(-1, 3); v = v[np.abs(v).sum(1) > 0]
                if len(v): acc[g].append(v[:: max(1, len(v) // 400)])
    return {g: np.concatenate(v) for g, v in acc.items() if v}
def cache_units(paths):
    acc = {"pose 7 kept": [], "hands": [], "face 28": []}
    for p in paths:
        x, m = nsl.load_seq(p); x = x.astype(np.float32)
        for g, sl in (("pose 7 kept", slice(0, 7)), ("hands", slice(7, 49)), ("face 28", slice(49, 77))):
            v = x[:, sl][m[:, sl]]
            if len(v): acc[g].append(v[:: max(1, len(v) // 400)])
    return {g: np.concatenate(v) for g, v in acc.items()}
def show(title, A, B):
    print(f"\n== {title}: percentiles p1 / p50 / p99  [min, max]")
    for g in A:
        for ax, c in enumerate("xyz"):
            f = lambda V: f"{np.percentile(V[:, ax], 1):+.3f} / {np.percentile(V[:, ax], 50):+.3f} / {np.percentile(V[:, ax], 99):+.3f}  [{V[:, ax].min():+.2f}, {V[:, ax].max():+.2f}]"
            print(f"{g:14s} {c} | train {f(A[g])} | test {f(B[g])}")
show("RAW (image-normalised: x,y in [0,1] = in frame; z relative depth)", raw(tr.path), raw(tt.path))
show("CACHE (shoulder centre = 0, unit = shoulder width; clipped to +-10)", cache_units(tr.path), cache_units(tt.path))
R = raw(tt.path)
for g in ("left hand", "right hand"):
    v = R[g]; print(f"test {g}: share of points outside [0,1] in x {np.mean((v[:,0]<0)|(v[:,0]>1)):.3f}, y {np.mean((v[:,1]<0)|(v[:,1]>1)):.3f}")
R = raw(tr.path)
for g in ("left hand", "right hand"):
    v = R[g]; print(f"train {g}: share of points outside [0,1] in x {np.mean((v[:,0]<0)|(v[:,0]>1)):.3f}, y {np.mean((v[:,1]<0)|(v[:,1]>1)):.3f}")
