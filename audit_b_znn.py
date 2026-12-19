# audit B: (1) hand z scale via tilt: |dz_raw| vs sqrt(L0^2 - l_xy^2) on palm bones; (2) signer identity from hand proportions (kNN)
import os, numpy as np, pandas as pd
D = os.environ["NSL_DATA"]
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d.groupby("participant_id"):
        g = g.sample(min(len(g), 120), random_state=2); rows += [("train", task, IX[p], pth) for pth in g.path]
rows += [("test", k, IX[p], pth) for k, p, pth in zip(te.task_type, te.participant_id, te.path)]
BON = [(0,5),(0,9),(0,17)]
FING = [(1,2,3,4),(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)]
out = []
for split, task, sg, pth in rows:
    z = np.load(D+"/"+pth); r = dict(split=split, task=task, sg=sg)
    for nm in ("left_hand", "right_hand"):
        H = z[nm]; hm = np.abs(H).sum((1, 2)) > 0
        if hm.sum() < 10: continue
        H = H[hm].astype(np.float64); k = nm[0]
        rat = []
        for i, j in BON:
            d = H[:, j]-H[:, i]; l = np.linalg.norm(d[:, :2], axis=-1); L0 = np.percentile(l, 95)
            ok = l < 0.8*L0
            if ok.sum() >= 5: rat.append(np.median(np.abs(d[ok, 2]) / np.sqrt(L0**2 - l[ok]**2)))
        if rat: r[k+"_zratio"] = np.median(rat)
        palm = np.percentile(np.linalg.norm(H[:, 9, :2]-H[:, 0, :2], axis=-1), 95)
        for f, ch in enumerate(FING):
            seg = sum(np.linalg.norm(H[:, ch[q+1], :2]-H[:, ch[q], :2], axis=-1) for q in range(3))
            r[f"{k}_f{f}"] = np.percentile(seg, 95) / palm
        r[k+"_pw"] = np.percentile(np.linalg.norm(H[:, 5, :2]-H[:, 17, :2], axis=-1), 95) / palm
        r[k+"_n"] = hm.mean()
    out.append(r)
df = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
g = df.groupby(["sg", "split", "task"]); t = g[["l_zratio", "r_zratio"]].median(); t.insert(0, "n", g.size()); print(t[t.n >= 3].to_string())
# identity: right-hand proportions (most present); kNN over training clips; LOO accuracy on train vs test agreement
F = [f"r_f{f}" for f in range(5)] + ["r_pw"]
d = df.dropna(subset=F).reset_index(drop=True); X = d[F].values
tr = d.split.values == "train"; mu, sd = X[tr].mean(0), X[tr].std(0); X = (X-mu)/sd
Xtr, ytr = X[tr], d.sg.values[tr]
def knn(x, excl=None, k=15):
    dist = np.linalg.norm(Xtr-x, axis=1)
    if excl is not None: dist[excl] = np.inf
    nn = ytr[np.argsort(dist)[:k]]; return np.bincount(nn, minlength=10)
itr = np.where(tr)[0]
loo = [np.argmax(knn(X[i], excl=n)) == ytr[n] for n, i in enumerate(itr)]
# chance-corrected: per-signer LOO acc for signers with test clips
print("train LOO acc", round(np.mean(loo), 3))
for s in sorted(set(d.sg[~tr])):
    a = [l for l, y in zip(loo, ytr) if y == s]; v = np.array([knn(X[i]) for i in np.where((~tr) & (d.sg.values == s))[0]])
    print(f"signer {s}: train-LOO acc {np.mean(a):.2f} (n {len(a)}); test n {len(v)} -> vote share by train signer", np.round(v.sum(0)/v.sum(), 2))
