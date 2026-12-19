# Aggregate-only train-vs-test audit of hand/temporal statistics (NDA: no per-clip output).
import os, numpy as np, pandas as pd, nsl
rng = np.random.default_rng(0)
t1, t2, test, *_, cache = nsl.setup()
pids = sorted(set(map(str, pd.concat([t1.participant_id, t2.participant_id, test.participant_id]))))
S = {p: i for i, p in enumerate(pids)}
trp = set(map(str, pd.concat([t1.participant_id, t2.participant_id])))
print("signers:", {i: ("train" if p in trp else "") + ("+test" if p in set(map(str, test.participant_id)) else "") for p, i in S.items()})
groups = []
for name, df, task in [("train", t2, "rec"), ("train", t1, "tra"),
                       ("test", test[test.task_type == "recognition"], "rec"), ("test", test[test.task_type == "translation"], "tra")]:
    for p, g in df.groupby(df.participant_id.astype(str)):
        ids = g.sequence_id.astype(int).values
        if len(ids) > 300: ids = rng.choice(ids, 300, replace=False)
        groups.append((name, task, S[p], ids))
TIPS = [4, 8, 12, 16, 20]
def nanmed(a): a = np.asarray(a, float); a = a[np.isfinite(a)]; return np.median(a) if len(a) else np.nan
def clip(x, m):
    x = x.astype(np.float32); T = len(x)
    lh, rh = m[:, 7:28].any(1), m[:, 28:49].any(1)
    fm = m[:, 49:77].all(1)
    r = dict(T=T, pL=lh.mean(), pR=rh.mean(), pB=(lh & rh).mean(), pN=(~lh & ~rh).mean())
    xt, mt = nsl.trim_idle(x, m); r["active"] = len(xt) / T
    if fm.sum() < 2: return r
    F = x[fm][:, 49:77]
    eye = F[:, 20:24, :2].mean(1); lip = F[:, :20, :2].mean(1)
    fh = np.median(np.linalg.norm(eye - lip, axis=1))  # face height (eyes->mouth), yaw-robust
    fw = np.median(np.linalg.norm(F[:, 20, :2] - F[:, 23, :2], axis=1))  # outer-eye width
    fc = np.median(F[:, :, :2].mean(1), 0)
    r.update(fh=fh, fw=fw)
    for s, o in (("L", 7), ("R", 28)):
        pm = m[:, o:o + 21].all(1)
        if pm.sum() < 3: continue
        H = x[pm][:, o:o + 21]
        hl = np.linalg.norm(H[:, 9, :2] - H[:, 0, :2], axis=1)
        r[f"hs{s}"] = np.median(hl); r[f"hsf{s}"] = np.median(hl) / fh
        r[f"hz{s}"] = np.median(H[:, :, 2].std(1)) / np.median(hl)  # hand depth spread / hand length
        r[f"hzabs{s}"] = np.median(H[:, :, 2].std(1))
        r[f"side{s}"] = np.median(H[:, 0, 0] - fc[0]) / fh  # wrist x relative to face centre
        r[f"hy{s}"] = np.median(H[:, 0, 1] - fc[1]) / fh
        # consecutive-frame motion (only adjacent present frames)
        idx = np.where(pm)[0]; ok = np.diff(idx) == 1
        if ok.sum() >= 2:
            W = x[:, o, :2]; d = np.linalg.norm(W[idx[1:]][ok] - W[idx[:-1]][ok], axis=1) / fh
            r[f"sp{s}"] = d.mean(); r[f"mot{s}"] = d.sum()
            r[f"dup{s}"] = (np.abs(x[idx[1:]][ok][:, o:o + 21] - x[idx[:-1]][ok][:, o:o + 21]).max((1, 2)) < 1e-6).mean()
        ok3 = (np.diff(idx)[1:] == 1) & ok[:-1] if len(ok) > 1 else np.array([], bool)
        if ok3.sum() >= 2:
            P = x[:, [o + t for t in TIPS], :2]
            a, b, c = P[idx[:-2]][ok3], P[idx[1:-1]][ok3], P[idx[2:]][ok3]
            acc = np.linalg.norm(a - 2 * b + c, axis=2).mean(1); vel = np.linalg.norm(c - a, axis=2).mean(1) / 2
            r[f"jit{s}"] = np.median(acc) / fh; r[f"hf{s}"] = np.median(acc) / max(np.median(vel), 1e-6)
            # stationary-hand jitter: frames with lowest velocity
            q = vel <= np.quantile(vel, 0.25); r[f"sjit{s}"] = np.median(acc[q]) / fh
    Fa = x[:, 49:77, :2]; i3 = np.where(fm[:-2] & fm[1:-1] & fm[2:])[0]
    if len(i3) > 2: r["fjit"] = np.median(np.linalg.norm(Fa[i3] - 2 * Fa[i3 + 1] + Fa[i3 + 2], axis=2).mean(1)) / fh
    for s, hp in (("L", lh), ("R", rh)):  # presence flicker: on/off switches per 100 frames
        r[f"flk{s}"] = np.abs(np.diff(hp.astype(int))).sum() / T * 100
        W = x[:, 7 if s == "L" else 28, :2]; k = 4; j = np.where(hp[:-k] & hp[k:])[0]
        if len(j) > 2: r[f"sp4{s}"] = np.mean(np.linalg.norm(W[j + k] - W[j], axis=1)) / k / fh  # noise-robust speed
    both = lh & rh & m[:, 7] & m[:, 28]
    if both.sum(): r["LleftofR"] = (x[both, 7, 0] < x[both, 28, 0]).mean()
    mL, mR = r.get("motL", 0), r.get("motR", 0)
    r["domR"] = float(mR > mL) if (mL + mR) > 0 else np.nan
    return r
rows = []
for name, task, s, ids in groups:
    for i in ids:
        r = clip(*cache[int(i)]); r.update(split=name, task=task, signer=s); rows.append(r)
D = pd.DataFrame(rows)
cols = ["T", "active", "pL", "pR", "pB", "pN", "domR", "fh", "fw", "hsL", "hsR", "hsfL", "hsfR", "hzL", "hzR", "hzabsL", "hzabsR",
        "sideL", "sideR", "hyL", "hyR", "LleftofR", "spL", "spR", "dupL", "dupR", "jitL", "jitR", "sjitL", "sjitR", "hfL", "hfR", "fjit", "flkL", "flkR", "sp4L", "sp4R"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
agg = D.groupby(["task", "split", "signer"])[cols].median()
agg.insert(0, "n", D.groupby(["task", "split", "signer"]).size())
for c in ["flkL", "flkR", "pL", "pR", "pB", "pN", "domR", "LleftofR", "dupL", "dupR"]: agg[c] = D.groupby(["task", "split", "signer"])[c].mean()
print("MEDIANS (means for rates/domR/LleftofR/dup) per task/split/signer")
agg = agg[agg.n >= 10]
for chunk in [cols[:8], cols[8:18], cols[18:26], cols[26:]]:
    print(agg[["n"] + chunk].round(3).to_string(), "\n")
print("pooled by task/split:"); print(D.groupby(["task", "split"])[cols].median().round(3).T.to_string())
