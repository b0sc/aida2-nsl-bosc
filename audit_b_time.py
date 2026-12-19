# audit B: temporal stats in raw coords, scaled by the yaw-robust face height (eye line -> mouth, y only)
import os, numpy as np, pandas as pd
D = os.environ["NSL_DATA"]
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d.groupby("participant_id"):
        g = g.sample(min(len(g), 150), random_state=4); rows += [("train", task, IX[p], pth) for pth in g.path]
rows += [("test", k, IX[p], pth) for k, p, pth in zip(te.task_type, te.participant_id, te.path)]
out = []
for split, task, sg, pth in rows:
    z = np.load(D+"/"+pth); F = z["face"]; fm = np.abs(F).sum((1, 2)) > 0; r = dict(split=split, task=task, sg=sg, T=len(F))
    if fm.sum() < 5: continue
    fh = np.median(np.abs((F[fm, 13, 1]+F[fm, 14, 1])/2 - (F[fm, 33, 1]+F[fm, 263, 1])/2))
    c = F[fm][:, [33, 263, 1, 152], :2].mean(1) / fh
    r["face_jit"] = np.median(np.linalg.norm(c[2:] - 2*c[1:-1] + c[:-2], axis=-1))
    r["face_vel"] = np.median(np.linalg.norm(np.diff(c, axis=0), axis=-1))
    for nm in ("right_hand", "left_hand"):
        H = z[nm]; hm = np.abs(H).sum((1, 2)) > 0; k = nm[0]
        if hm.sum() < 5: continue
        idx = np.where(hm)[0]; r[k+"_span"] = idx[-1] - idx[0] + 1
        run = hm[1:] & hm[:-1]
        w = H[:, 0, :2] / fh
        v = np.linalg.norm(np.diff(w, axis=0), axis=-1)[run]; r[k+"_vel"] = np.median(v); r[k+"_path"] = v.sum()
        a3 = hm[2:] & hm[1:-1] & hm[:-2]
        if a3.sum() > 3: r[k+"_jit"] = np.median(np.linalg.norm(w[2:] - 2*w[1:-1] + w[:-2], axis=-1)[a3])
        r[k+"_gaps"] = np.sum(np.diff(hm.astype(int)) == 1)  # number of re-appearances
    out.append(r)
df = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
g = df.groupby(["sg", "split", "task"]); t = g.median(numeric_only=True); t.insert(0, "n", g.size()); print(t[t.n >= 3].to_string())
