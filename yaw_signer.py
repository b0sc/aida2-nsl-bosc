"""19 Dec: per-signer head yaw/pitch from the 3D face points (PCA plane normal), train vs test; then face_wh after rotating the face
points by -yaw about the vertical axis. If test yaw is offset and de-rotation restores train face_wh, the test camera is turned
(aggregates only, NDA)."""
import numpy as np, pandas as pd, nsl
t1, t2, test, *_, cache = nsl.setup()
FACE = list(range(49, 77))
def yaw_clip(sid):
    x, m = cache[int(sid)]; fm = m[:, FACE].all(1)
    if fm.sum() < 3: return [np.nan] * 5
    F = x[fm][:, FACE].astype(np.float64)                      # (t, 28, 3)
    ys, ps, zr = [], [], []
    for f in F[:: max(1, len(F) // 12)]:
        c = f - f.mean(0); n = np.linalg.svd(c)[2][-1]
        if n[2] < 0: n = -n                                      # normal points along +z
        ys.append(np.degrees(np.arctan2(n[0], n[2]))); ps.append(np.degrees(np.arctan2(n[1], n[2])))
        zr.append(np.ptp(f[:, 2]) / (np.ptp(f[:, 0]) + 1e-9))
    yaw = np.median(ys); r = np.radians(yaw)
    R = np.array([[np.cos(r), 0, -np.sin(r)], [0, 1, 0], [np.sin(r), 0, np.cos(r)]])
    Fr = F @ R.T
    wh0 = np.median(np.ptp(F[..., 0], 1) / (np.ptp(F[..., 1], 1) + 1e-9)); wh1 = np.median(np.ptp(Fr[..., 0], 1) / (np.ptp(Fr[..., 1], 1) + 1e-9))
    return [yaw, np.median(ps), np.median(zr), wh0, wh1]
tr = pd.concat([t1.assign(task="T1"), t2.assign(task="T2")]); te = test.assign(task=np.where(test.task_type == "recognition", "T2", "T1"))
for i, p in enumerate(sorted(te.participant_id.unique())):
    for task in ("T2", "T1"):
        a = tr[(tr.participant_id == p) & (tr.task == task)]; b = te[(te.participant_id == p) & (te.task == task)]
        if len(b) < 3: continue
        A = np.array([yaw_clip(s) for s in a.sequence_id.sample(min(len(a), 200), random_state=0)]); B = np.array([yaw_clip(s) for s in b.sequence_id])
        f = lambda Z, j: np.nanmedian(Z[:, j])
        print(f"signer {i} {task} (test n={len(b)}): yaw {f(A,0):+.1f} -> {f(B,0):+.1f} deg | pitch {f(A,1):+.1f} -> {f(B,1):+.1f} | z/x depth ratio {f(A,2):.2f} -> {f(B,2):.2f} | face_wh {f(A,3):.3f} -> {f(B,3):.3f} | de-yawed face_wh {f(A,4):.3f} -> {f(B,4):.3f}")
