# Aggregate-only: duplicated hands (L and R landmarked on the same physical hand), hand-centre x offset vs face, hand z noise.
import numpy as np, pandas as pd, nsl
rng = np.random.default_rng(0)
t1, t2, test, *_, cache = nsl.setup()
pids = sorted(set(map(str, pd.concat([t1.participant_id, t2.participant_id, test.participant_id]))))
G = [("rec", 4, t2, "train"), ("rec", 4, test[test.task_type == "recognition"], "test"), ("rec", 8, t2, "train"), ("rec", 8, test[test.task_type == "recognition"], "test"),
     ("rec", 3, t2, "train"), ("rec", 3, test[test.task_type == "recognition"], "test"), ("tra", 7, t1, "train"), ("tra", 7, test[test.task_type == "translation"], "test")]
def st(x, m):
    x = x.astype(np.float32); fm = m[:, 49:77].all(1)
    if fm.sum() < 3: return {}
    F = x[fm][:, 49:77]; fh = np.median(np.linalg.norm(F[:, 20:24, :2].mean(1) - F[:, :20, :2].mean(1), axis=1)); fc = np.median(F[:, :, :2].mean(1), 0)
    L, R = m[:, 7:28].all(1), m[:, 28:49].all(1); B = L & R; r = {}
    if B.sum():
        d = np.linalg.norm(x[B, 7:28, :2].mean(1) - x[B, 28:49, :2].mean(1), axis=1) / fh
        r["dupHand"] = (d < 0.3).mean(); r["crossed"] = (x[B, 7, 0] < x[B, 28, 0]).mean()
    for o, s in ((7, "L"), (28, "R")):
        p = L if s == "L" else R
        if p.sum() < 5: continue
        r[f"cx{s}"] = np.median(x[p, o:o + 21, 0].mean(1) - fc[0]) / fh
        z = x[:, o:o + 21, 2] - x[:, o:o + 1, 2]; j = np.where(p[:-1] & p[1:])[0]  # hand-local z frame-to-frame noise
        if len(j) > 3: r[f"zD1{s}"] = np.median(np.abs(z[j + 1] - z[j]).mean(1)) / fh
    return r
rows = []
for task, s, df, split in G:
    ids = df.sequence_id[df.participant_id.astype(str) == pids[s]].astype(int).values
    if len(ids) > 300: ids = rng.choice(ids, 300, replace=False)
    D = pd.DataFrame([st(*cache[int(i)]) for i in ids]); r = D.mean(numeric_only=True) if False else D.median(); 
    for c in ("dupHand", "crossed"): r[c] = D[c].mean() if c in D else np.nan
    r["task"], r["signer"], r["split"], r["n"] = task, s, split, len(ids); rows.append(r)
pd.set_option("display.width", 200)
R = pd.DataFrame(rows).set_index(["task", "signer", "split"]); R["cx_mid"] = (R.cxL + R.cxR) / 2
print(R.round(4).to_string())
