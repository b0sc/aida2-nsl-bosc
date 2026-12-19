"""19 Dec: is the test pose misregistration ONE per-clip transform? Per clip, fit pose->hand wrist correspondence
(pose 5/6 vs hand wrists 7/28) with (a) pure offset, (b) per-axis scale + offset. Report the residual (shoulder widths) and the fitted
scales for train vs test, per task. If (b) leaves a small residual with scale != 1 in test, the pose model used another image frame.
Aggregates only (NDA)."""
import numpy as np, pandas as pd, nsl
t1, t2, test, *_, cache = nsl.setup()
def fit(sid):
    x, m = cache[int(sid)]; x = x[..., :2].astype(np.float32)
    P, H = [], []
    for pj, hj in ((5, 7), (6, 28)):  # pose wrists vs hand-model wrists (pairing as in nsl.pose_offset)
        ok = m[:, pj] & m[:, hj]
        P.append(x[ok, pj]); H.append(x[ok, hj])
    P, H = np.concatenate(P), np.concatenate(H)
    if len(P) < 8: return None
    r0 = np.linalg.norm(P - H - np.median(P - H, 0), axis=1).mean()
    sc, res = [], []
    for ax in (0, 1):  # H = a * P + b per axis
        A = np.c_[P[:, ax], np.ones(len(P))]; coef, *_ = np.linalg.lstsq(A, H[:, ax], rcond=None)
        sc.append(coef[0]); res.append(H[:, ax] - A @ coef)
    r1 = np.linalg.norm(np.stack(res, 1), axis=1).mean()
    gap = np.linalg.norm(P - H, axis=1).mean()
    return gap, r0, r1, sc[0], sc[1], np.ptp(P[:, 0]), np.ptp(P[:, 1])
for name, ids in (("train T2", t2.sequence_id.sample(300, random_state=0)), ("train T1", t1.sequence_id),
                  ("test T2", test.sequence_id[test.task_type == "recognition"]), ("test T1", test.sequence_id[test.task_type == "translation"])):
    R = np.array([r for r in (fit(s) for s in ids) if r is not None])
    print(f"{name:9s} n={len(R)}: raw gap {np.median(R[:,0]):.3f} | resid offset-only {np.median(R[:,1]):.3f} | resid scale+offset {np.median(R[:,2]):.3f} | "
          f"scale x {np.median(R[:,3]):.2f} (IQR {np.percentile(R[:,3],25):.2f}-{np.percentile(R[:,3],75):.2f}) y {np.median(R[:,4]):.2f} (IQR {np.percentile(R[:,4],25):.2f}-{np.percentile(R[:,4],75):.2f}) | pose wrist range x {np.median(R[:,5]):.2f} y {np.median(R[:,6]):.2f}")
