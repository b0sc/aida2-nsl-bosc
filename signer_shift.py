"""19 Dec: per-signer TRAIN vs TEST geometry using only reliable landmarks (shoulders, hands, face); aggregates only (NDA).
Coordinates per frame: origin = shoulder midpoint, unit = shoulder width."""
import numpy as np, pandas as pd, nsl
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
LW, RW, LM, RM = 7, 28, 16, 37  # hand wrists, middle-finger MCPs
FACE = list(range(49, 77))
def stats(sids):
    rows = []
    for s in sids:
        x, m = cache[int(s)]; x = x.astype(np.float32)
        ok = m[:, 1] & m[:, 2]
        if ok.sum() < 3: continue
        c = (x[ok, 1, :2] + x[ok, 2, :2]) / 2; w = np.linalg.norm(x[ok, 1, :2] - x[ok, 2, :2], axis=1)[:, None]
        xx, mm = x[ok], m[ok]
        n = lambda j: ((xx[mm[:, j], j, :2] - c[mm[:, j]]) / w[mm[:, j]])
        r = {}
        r["shw_px"] = np.median(w)
        roll = np.degrees(np.arctan2(xx[:, 1, 1] - xx[:, 2, 1], xx[:, 1, 0] - xx[:, 2, 0])); r["roll"] = np.median(np.abs(roll))
        fm = mm[:, FACE].all(1)
        if fm.any(): r["face_y"] = np.median(((xx[fm][:, FACE, 1].mean(1)) - c[fm, 1]) / w[fm, 0])
        for nm, j, k in (("R", RW, RM), ("L", LW, LM)):
            r[f"{nm}_det"] = mm[:, j].mean()
            if mm[:, j].sum() >= 2:
                p = n(j); r[f"{nm}_x"], r[f"{nm}_y"] = np.median(p[:, 0]), np.median(p[:, 1])
                both = mm[:, j] & mm[:, k]
                if both.any(): r[f"{nm}_size"] = np.median(np.linalg.norm(xx[both, j, :2] - xx[both, k, :2], axis=1) / w[both, 0])
        r["len"] = len(x); rows.append(r)
    return pd.DataFrame(rows).median(numeric_only=True)
pids = sorted(test.participant_id.unique())
cols = ["shw_px", "roll", "face_y", "R_det", "R_x", "R_y", "R_size", "L_det", "L_x", "L_y", "L_size", "len"]
for task, tr in (("recognition", t2), ("translation", t1)):
    print(f"== {task}")
    for i, p in enumerate(pids):
        te = test[(test.participant_id == p) & (test.task_type == task)]
        trp = tr[tr.participant_id == p]
        if len(te) == 0: continue
        a, b = stats(trp.sequence_id), stats(te.sequence_id)
        print(f"signer {i}: train n={len(trp)} test n={len(te)}")
        print("   " + " ".join(f"{c}:{a.get(c, np.nan):.2f}>{b.get(c, np.nan):.2f}" for c in cols))
