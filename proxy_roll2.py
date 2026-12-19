"""19 Dec (Mac): label-free check of an eye-line roll repair and a hand-gap fill on top of the X25 test pipeline (aggregates only, NDA).
Same proxy as proxy_zdy.py (mean top-1 centred cosine of test embeddings to training; control = wrong way)."""
import os, numpy as np, pandas as pd, torch, nsl
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
def eroll(x, m):
    ok = m[:, 69] & m[:, 72]
    if ok.sum() < 3: return None
    v = x[ok][:, 72, :2].astype(np.float32) - x[ok][:, 69, :2].astype(np.float32)
    return float(np.median(np.arctan2(v[:, 1], v[:, 0])))
tr = pd.concat([t1[["sequence_id", "participant_id"]], t2[["sequence_id", "participant_id"]]])
TGT = {p: np.median([r for r in (eroll(*raw[int(s)]) for s in g.sequence_id) if r is not None]) for p, g in tr.groupby("participant_id")}
def roll_repair(c, k):
    out = dict(c); ds = []
    for s, p in zip(test.sequence_id, test.participant_id):
        x, m = c[int(s)]; r = eroll(x, m)
        if r is None or p not in TGT: continue
        a = k * (TGT[p] - r); ds.append(np.degrees(a)); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        x = x.astype(np.float32).copy(); fm = m[:, 49:77].all(1); cen = x[:, 49:77, :2].mean(1); cen[~fm] = np.median(cen[fm], 0) if fm.any() else 0
        x[..., :2] = (x[..., :2] - cen[:, None]) @ R.T + cen[:, None]; x[~m] = 0; out[int(s)] = (x.astype(np.float16), m)
    print(f"roll-repair k={k}: median |rot| {np.median(np.abs(ds)):.1f} deg, per-clip", flush=True)
    return out
def gapfill(c, maxgap=3):
    out = dict(c); n = 0
    for s in test.sequence_id:
        x, m = c[int(s)]; x = x.astype(np.float32).copy(); m = m.copy()
        for part in (nsl.LH, nsl.RH):
            p = m[:, part].any(1); idx = np.where(p)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if 1 < b - a <= maxgap + 1:
                    for t in range(a + 1, b):
                        w = (t - a) / (b - a); x[t, part] = (1 - w) * x[a, part] + w * x[b, part]; m[t, part] = m[a, part] | m[b, part]; n += 1
        out[int(s)] = (x.astype(np.float16), m)
    print(f"gap-fill: {n} hand frames filled", flush=True)
    return out
os.environ.update(NSL_SMOOTH="1", NSL_DEYAW_TASK="t1", NSL_SHREPAIR_TASK="t2")
base = nsl.zfix_repair(raw, test, 1.0); base = nsl.smooth_repair(base, test); base = nsl.deyaw_repair(base, t1, t2, test)
def fin(c, task="t2"):
    os.environ["NSL_SHREPAIR_TASK"] = task; return nsl.shoulder_repair(c, t1, t2, test)
def rollT1(c, k):
    r = roll_repair(c, k); out = dict(c)
    for s in test.sequence_id[test.task_type == "translation"]: out[int(s)] = r[int(s)]
    return out
V = {"X25 pipeline": fin(base), "+ shoulder repair T1": fin(base, "both"), "+ roll T1": fin(rollT1(base, 1)),
     "+ shoulder T1 + roll T1": fin(rollT1(base, 1), "both"), "+ shoulder T1 + roll T1 + gapfill": fin(rollT1(gapfill(base), 1), "both"),
     "control: roll T1 -1 + shoulder T1": fin(rollT1(base, -1), "both")}
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]; te1 = [int(s) for s in test.sequence_id[test.task_type == "translation"]]
gal = [int(s) for s in t2.sequence_id]; t1s = [int(s) for s in t1.sequence_id]; glab = np.array([sign_index[s] for s in t2.sign])
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    n = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval(); nets.append(n)
def emb(c, sids, L):
    with torch.no_grad(): return sum(nsl.predict(n, nsl.mask_pose(c), sids, L)[2] for n in nets) / len(nets)
def unit(A, mu): A = A - mu; return A / np.linalg.norm(A, axis=1, keepdims=True)
G = emb(raw, gal, nsl.L_T2); mu = G.mean(0, keepdims=True); Gn = unit(G, mu)
G1 = emb(raw, t1s, nsl.L_T1); mu1 = G1.mean(0, keepdims=True); G1n = unit(G1, mu1)
tops = {}
for name, c in V.items():
    C = unit(emb(c, te2, nsl.L_T2), mu) @ Gn.T; tops[name] = glab[C.argmax(1)]
    C1 = unit(emb(c, te1, nsl.L_T1), mu1) @ G1n.T
    print(f"[{name:20s}] T2 top-1 cos {C.max(1).mean():.4f} | T1 top-1 cos {C1.max(1).mean():.4f} | T2 top-1 changed vs X25 {int(np.sum(tops[name] != tops['X25 pipeline']))}", flush=True)
