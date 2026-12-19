# audit B: framing - fraction of detected hand frames touching the image border, and coordinate range of hands
import os, numpy as np, pandas as pd
D = os.environ["NSL_DATA"]
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for d, task in [(t1, "translation"), (t2, "recognition")]:
    for p, g in d[d.participant_id.map(IX).isin([0, 3, 4, 7, 8])].groupby("participant_id"):
        g = g.sample(min(len(g), 150), random_state=6); rows += [("train", task, IX[p], pth) for pth in g.path]
rows += [("test", k, IX[p], pth) for k, p, pth in zip(te.task_type, te.participant_id, te.path)]
out = []
for split, task, sg, pth in rows:
    z = np.load(D+"/"+pth); r = dict(split=split, task=task, sg=sg)
    H = np.concatenate([z["left_hand"], z["right_hand"]]); hm = np.abs(H).sum((1, 2)) > 0
    if hm.sum() == 0: continue
    H = H[hm]; mn, mx = H[..., :2].min(1), H[..., :2].max(1)
    r["edge_bottom"] = np.mean(mx[:, 1] > 0.97); r["edge_side"] = np.mean((mn[:, 0] < 0.03) | (mx[:, 0] > 0.97)); r["edge_top"] = np.mean(mn[:, 1] < 0.03)
    r["hand_ymax"] = np.percentile(mx[:, 1], 95); r["hand_xmin"] = np.percentile(mn[:, 0], 5); r["hand_xmax"] = np.percentile(mx[:, 0], 95)
    P_ = z["pose"]; r["pose_wrist_y_out"] = np.mean((P_[:, [15, 16], 1] > 1).any(1))
    out.append(r)
df = pd.DataFrame(out); pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
g = df.groupby(["sg", "split", "task"]); t = g.mean(numeric_only=True); t.insert(0, "n", g.size()); print(t[t.n >= 3].to_string())
