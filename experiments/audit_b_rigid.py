# audit B: per clip, find y-aspect a and z-scale s that make rigid palm / face distances most constant over frames
# (coords scaled to (x, a*y, s*z)); also raw wrist-z stats. Aggregate medians per (signer, split, task).
import os, numpy as np, pandas as pd
D = os.environ["NSL_DATA"]
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d.groupby("participant_id"):
        g = g.sample(min(len(g), 60), random_state=1); rows += [("train", task, IX[p], pth) for pth in g.path]
rows += [("test", k, IX[p], pth) for k, p, pth in zip(te.task_type, te.participant_id, te.path)]
HB = [(0,5),(0,17),(5,17),(0,9),(5,9),(9,13),(13,17),(0,13)]
FB = [(33,263),(133,362),(33,1),(263,1),(1,152),(10,152),(234,454),(33,152),(263,152),(10,1)]
A = np.linspace(0.4, 2.4, 41); S = np.linspace(0, 4, 41)
def fit(X, B):
    d = np.stack([X[:, i]-X[:, j] for i, j in B], 1)  # T,B,3
    best = (np.inf, 0, 0)
    for a in A:
        for s in S:
            L = np.sqrt(d[..., 0]**2 + (a*d[..., 1])**2 + (s*d[..., 2])**2)
            cv = np.mean(L.std(0) / L.mean(0))
            if cv < best[0]: best = (cv, a, s)
    return best
out = []
for split, task, sg, pth in rows:
    z = np.load(D+"/"+pth); r = dict(split=split, task=task, sg=sg)
    for nm in ("left_hand", "right_hand"):
        H = z[nm]; hm = np.abs(H).sum((1, 2)) > 0
        if hm.sum() >= 10:
            H = H[hm]; cv, a, s = fit(H, HB); r[nm[0]+"_a"], r[nm[0]+"_s"], r[nm[0]+"_cv"] = a, s, cv
            r[nm[0]+"_w0z_absmed"] = np.median(np.abs(H[:, 0, 2])); r[nm[0]+"_w0z_std"] = H[:, 0, 2].std()
            r[nm[0]+"_zero_frac"] = np.mean(np.abs(H[:, 0, 2]) < 1e-6)
    F = z["face"]; fm = np.abs(F).sum((1, 2)) > 0
    if fm.sum() >= 10:
        F = F[fm][:: max(1, fm.sum()//60)]; cv, a, s = fit(F, FB); r.update(f_a=a, f_s=s, f_cv=cv)
        r["f_zmean_std"] = F[..., 2].mean(1).std()
    out.append(r)
df = pd.DataFrame(out); g = df.groupby(["sg", "split", "task"]); t = g.median(numeric_only=True); t.insert(0, "n", g.size())
pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
print(t[t.n >= 3].to_string())
