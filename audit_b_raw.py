# audit B: aggregate raw-geometry stats per (split, task, signer index). Writes per-clip stats to /tmp/audit_b_raw.pkl
import os, numpy as np, pandas as pd
D = os.environ["NSL_DATA"]; rng = np.random.default_rng(0)
t1 = pd.read_csv(D+"/train_t1.csv"); t2 = pd.read_csv(D+"/train_t2.csv"); te = pd.read_csv(D+"/test.csv")
P = sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id)); IX = {q:i for i,q in enumerate(P)}
rows = []
for name, d, task in [("train", t1, "translation"), ("train", t2, "recognition")]:
    for p, g in d.groupby("participant_id"):
        g = g.sample(min(len(g), 150), random_state=0)
        rows += [(name, task, IX[p], s, pth) for s, pth in zip(g.sequence_id, g.path)]
rows += [("test", k, IX[p], s, pth) for s, k, p, pth in zip(te.sequence_id, te.task_type, te.participant_id, te.path)]
def ang(v): return np.degrees(np.arctan2(v[..., 1], v[..., 0]))
out, palm = [], []
for split, task, sg, sid, pth in rows:
    a = np.load(D+"/"+pth); pose, lh, rh, face = a["pose"], a["left_hand"], a["right_hand"], a["face"]
    T = len(pose); r = dict(split=split, task=task, sg=sg, sid=sid, T=T)
    r["nan"] = sum(np.isnan(a[k]).sum() for k in a.files)
    pm, lm, rm, fm = [~(np.abs(np.nan_to_num(x[..., :3])).sum((1, 2)) == 0) for x in (pose, lh, rh, face)]
    r.update(pres_pose=pm.mean(), pres_lh=lm.mean(), pres_rh=rm.mean(), pres_face=fm.mean())
    r["dup_face"] = np.mean(np.all(face[1:] == face[:-1], (1, 2))[fm[1:] & fm[:-1]]) if (fm[1:] & fm[:-1]).any() else np.nan
    r["dup_hand"] = np.mean(np.all(rh[1:] == rh[:-1], (1, 2))[rm[1:] & rm[:-1]]) if (rm[1:] & rm[:-1]).any() else np.nan
    if fm.sum() >= 3:
        F = face[fm]; io = np.linalg.norm(F[:, 263, :2] - F[:, 33, :2], axis=-1)
        r.update(fx=np.median(F[..., 0].mean(1)), fy=np.median(F[..., 1].mean(1)),
                 fxs=np.median(np.ptp(F[..., 0], 1)), fys=np.median(np.ptp(F[..., 1], 1)), io=np.median(io),
                 froll=np.median(ang(F[:, 263, :2] - F[:, 33, :2])),
                 eye_mouth=np.median(((F[:, 13, 1]+F[:, 14, 1])/2 - (F[:, 33, 1]+F[:, 263, 1])/2) / io),
                 nose_up=np.median(((F[:, 33, 1]+F[:, 263, 1])/2 - F[:, 1, 1]) / io),
                 nose_dz=np.median((F[:, 1, 2] - F[..., 2].mean(1)) / io), fzs=np.median(np.ptp(F[..., 2], 1) / io),
                 fz=np.median(F[..., 2].mean(1)))
        fc = np.median(F[..., :2].mean(1), 0); IO = r["io"]
    else: fc = None
    if pm.any():
        S = pose[pm]; sw = np.linalg.norm(S[:, 11, :2]-S[:, 12, :2], axis=-1); sc = (S[:, 11, :2]+S[:, 12, :2])/2
        r.update(sw=np.median(sw), shroll=np.median(ang(S[:, 11, :2]-S[:, 12, :2])), shy=np.median(sc[:, 1]), shx=np.median(sc[:, 0]),
                 shvis=np.median(S[:, [11, 12], 3]), wrvis=np.median(S[:, [15, 16], 3]), nosevis=np.median(S[:, 0, 3]),
                 shz=np.median(S[:, [11, 12], 2]), pose_nz=np.median(S[:, 0, 2]))
        if fc is not None:
            r["io_over_sw"] = IO / r["sw"]  # face scale in cache units (cache divides by shoulder width)
            r["lean"] = np.degrees(np.arctan2(fc[0]-np.median(sc[:, 0]), np.median(sc[:, 1])-fc[1]))
    for nm, H, hm in (("lh", lh, lm), ("rh", rh, rm)):
        if hm.sum() >= 2 and fc is not None:
            Hh = H[hm]; pl = np.linalg.norm(Hh[:, 9, :2]-Hh[:, 0, :2], axis=-1)
            r[nm+"_wy"] = np.median((Hh[:, 0, 1]-fc[1]) / IO); r[nm+"_wx"] = np.median((Hh[:, 0, 0]-fc[0]) / IO)
            r[nm+"_palm"] = np.percentile(pl, 90) / IO
            r[nm+"_zs"] = np.median(np.ptp(Hh[..., 2], 1)) / np.percentile(pl, 90)
            r[nm+"_tipz"] = np.median(Hh[:, [4, 8, 12, 16, 20], 2].mean(1) - Hh[:, 0, 2]) / np.percentile(pl, 90)
            r[nm+"_w0z"] = np.median(Hh[:, 0, 2])
            r[nm+"_wz_minus_fz"] = np.median(Hh[:, 0, 2]) - r.get("fz", np.nan)
            v = Hh[:, 9, :2]-Hh[:, 0, :2]
            k = rng.choice(len(v), min(len(v), 30), replace=False)
            palm += [(split, task, sg, nm, float(a_), float(b_)) for a_, b_ in v[k]]
    out.append(r)
df = pd.DataFrame(out); pd.to_pickle((df, pd.DataFrame(palm, columns=["split", "task", "sg", "h", "dx", "dy"])), "/tmp/audit_b_raw.pkl")
print("clips", len(df))
