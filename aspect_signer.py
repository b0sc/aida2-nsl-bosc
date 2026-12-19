"""19 Dec: per-signer horizontal squash check, train vs test (aggregates only, NDA). Ratios are invariant to scale/translation:
face_wh = x-extent / y-extent of the 28 face points (median over frames); hand_wh = palm width (index MCP-pinky MCP) / palm length
(wrist-middle MCP), 2D. If test/train < 1 for every signer and both measures agree, x is compressed in test."""
import numpy as np, pandas as pd, nsl
t1, t2, test, *_, cache = nsl.setup()
FACE = list(range(49, 77))
def meas(sid):
    x, m = cache[int(sid)]; x = x[..., :2].astype(np.float32); out = [np.nan, np.nan]
    fm = m[:, FACE].all(1)
    if fm.sum() >= 3:
        f = x[fm][:, FACE]; out[0] = np.median(np.ptp(f[..., 0], 1) / (np.ptp(f[..., 1], 1) + 1e-6))
    v = []
    for w0 in (7, 28):
        hm = m[:, w0] & m[:, w0 + 5] & m[:, w0 + 17] & m[:, w0 + 9]
        if hm.sum() >= 3:
            v.append(np.median(np.linalg.norm(x[hm, w0 + 5] - x[hm, w0 + 17], axis=1) / (np.linalg.norm(x[hm, w0 + 9] - x[hm, w0], axis=1) + 1e-6)))
    if v: out[1] = np.mean(v)
    return out
tr = pd.concat([t1.assign(task="T1"), t2.assign(task="T2")]); te = test.assign(task=np.where(test.task_type == "recognition", "T2", "T1"))
for i, p in enumerate(sorted(te.participant_id.unique())):
    for task in ("T2", "T1"):
        a = tr[(tr.participant_id == p) & (tr.task == task)]; b = te[(te.participant_id == p) & (te.task == task)]
        if len(b) == 0: continue
        A = np.array([meas(s) for s in a.sequence_id.sample(min(len(a), 300), random_state=0)]); B = np.array([meas(s) for s in b.sequence_id])
        fa, fb, ha, hb = np.nanmedian(A[:, 0]), np.nanmedian(B[:, 0]), np.nanmedian(A[:, 1]), np.nanmedian(B[:, 1])
        print(f"signer {i} {task}: train n={len(a)} test n={len(b)} | face_wh {fa:.3f} -> {fb:.3f} (x{fb/fa:.3f}) | palm_wh {ha:.3f} -> {hb:.3f} (x{hb/ha:.3f})")
