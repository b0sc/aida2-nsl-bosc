"""19 Dec: are the test POSE SHOULDERS misregistered? Compare train vs test, per signer, of
(a) hand wrists relative to the shoulder midpoint and (b) relative to the face centre, both in face-width units.
If (b) is stable while (a) moves, the shoulders are the problem. Aggregates only (NDA)."""
import numpy as np, pandas as pd, nsl
t1, t2, test, *_, cache = nsl.setup()
FACE = list(range(49, 77)); RW, LW = 28, 7
def agg(sids):
    out = {k: [] for k in ("Rs", "Rf", "Ls", "Lf", "fw_sw", "face_s")}
    for s in sids:
        x, m = cache[int(s)]; x = x[..., :2].astype(np.float32)
        ok = m[:, 1] & m[:, 2] & m[:, FACE].all(1)
        if ok.sum() < 3: continue
        x, mm = x[ok], m[ok]
        sh = (x[:, 1] + x[:, 2]) / 2; sw = np.linalg.norm(x[:, 1] - x[:, 2], axis=1)
        fc = x[:, FACE].mean(1); fw = x[:, FACE, 0].max(1) - x[:, FACE, 0].min(1)
        out["fw_sw"].append(np.median(fw / sw)); out["face_s"].append(np.median((fc - sh) / fw[:, None], 0))
        for nm, j in (("R", RW), ("L", LW)):
            d = mm[:, j]
            if d.sum() >= 2:
                out[nm + "s"].append(np.median((x[d, j] - sh[d]) / fw[d, None], 0)); out[nm + "f"].append(np.median((x[d, j] - fc[d]) / fw[d, None], 0))
    return {k: np.median(np.array(v), 0) if len(v) else np.nan for k, v in out.items()}
pids = sorted(test.participant_id.unique())
f = lambda v: np.array2string(np.round(np.atleast_1d(v), 2), separator=",")
for task, tr in (("recognition", t2), ("translation", t1)):
    for i, p in enumerate(pids):
        te = test[(test.participant_id == p) & (test.task_type == task)]
        if len(te) < 3: continue
        a, b = agg(tr[tr.participant_id == p].sequence_id), agg(te.sequence_id)
        print(f"{task[:5]} signer {i} (test n={len(te)}): face-shoulder offset {f(a['face_s'])}>{f(b['face_s'])}  facew/shw {a['fw_sw']:.2f}>{b['fw_sw']:.2f}")
        for nm in ("R", "L"):
            print(f"    {nm} wrist rel. SHOULDERS {f(a[nm + 's'])}>{f(b[nm + 's'])}   rel. FACE {f(a[nm + 'f'])}>{f(b[nm + 'f'])}")
