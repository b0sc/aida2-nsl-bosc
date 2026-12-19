# audit B: z-related inputs as the model sees them (cache units, feats() conventions), aggregated per (signer, split, task)
import os, numpy as np, pandas as pd, nsl
t1, t2, test, *_ , cache = nsl.setup()
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(test.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d.groupby("participant_id"):
        g = g.sample(min(len(g), 150), random_state=3); rows += [("train", task, IX[p], s) for s in g.sequence_id]
rows += [("test", k, IX[p], s) for k, p, s in zip(test.task_type, test.participant_id, test.sequence_id)]
out = []
for split, task, sg, sid in rows:
    x, m = cache[int(sid)]; x = x.astype(np.float32); r = dict(split=split, task=task, sg=sg)
    fm = m[:, 49]
    if fm.sum() > 2:
        fz = x[fm, 49:77, 2].mean(1); r["face_z"] = np.median(fz); r["face_z_vel"] = np.median(np.abs(np.diff(fz)))
        r["face_xy_vel"] = np.median(np.linalg.norm(np.diff(x[fm, 49:77, :2].mean(1), axis=0), axis=-1))
    for k, o in (("l", 7), ("r", 28)):
        hm = m[:, o]
        if hm.sum() < 3: continue
        h = x[hm, o:o+21]; r[k+"_wz"] = np.median(h[:, 0, 2])
        if fm.sum() > 2: r[k+"_wz_rel_face"] = np.median(h[:, 0, 2]) - r["face_z"]
        both = hm[1:] & hm[:-1]
        if both.sum() > 2:
            v = np.diff(x[:, o], axis=0)[both]; r[k+"_vz"] = np.median(np.abs(v[:, 2])); r[k+"_vxy"] = np.median(np.linalg.norm(v[:, :2], axis=-1))
        rel = h - h[:, :1]; sc = np.linalg.norm(rel[..., :2], axis=-1).max(1)
        r[k+"_relz"] = np.median(np.abs(rel[..., 2]).mean(1) / (sc + 1e-4))
    out.append(r)
df = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
g = df.groupby(["sg", "split", "task"]); t = g.median(numeric_only=True); t.insert(0, "n", g.size()); print(t[t.n >= 3].to_string())
