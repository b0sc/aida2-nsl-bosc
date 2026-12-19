"""19 Dec: collect figure data for the internal data-visualisation PDF (NDA: no sign labels / phrases / ids; skeleton coordinates of
a few anonymous clips stay on the team machines). Writes work/viz_data.pkl."""
import os, pickle, numpy as np, pandas as pd, torch, nsl
from sklearn.decomposition import PCA
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
P = sorted(set(t1.participant_id) | set(t2.participant_id) | set(test.participant_id)); PIX = {p: i for i, p in enumerate(P)}
W = nsl.metric._words
D = {}
# ---- overview counts
D["signers"] = [dict(i=i, trT2=int((t2.participant_id == p).sum()), trT1=int((t1.participant_id == p).sum()),
                     teT2=int(((test.participant_id == p) & (test.task_type == "recognition")).sum()),
                     teT1=int(((test.participant_id == p) & (test.task_type == "translation")).sum())) for i, p in enumerate(P)]
D["clips_per_class"] = t2.sign.value_counts().values
D["words_per_phrase"] = np.array([len(W(p)) for p in t1.phrase])
D["word_freq"] = np.sort(pd.Series([w for p in t1.phrase for w in W(p)]).value_counts().values)[::-1]
L = lambda ids: np.array([len(cache[int(s)][0]) for s in ids])
D["len"] = {"train T2": L(t2.sequence_id), "train T1": L(t1.sequence_id),
            "test T2": L(test.sequence_id[test.task_type == "recognition"]), "test T1": L(test.sequence_id[test.task_type == "translation"])}
# ---- pick anonymous example clips (main signers), raw image coordinates
def rawclip(path):
    with np.load(nsl.DATA / path) as a:
        return {k: a[k][..., :3].astype(np.float32) for k in ("pose", "left_hand", "right_hand", "face")}
def pick(df, pid, seed):
    g = df[df.participant_id == pid]
    sc = [(cache[int(s)][1][:, 7:49].any(1).mean(), s, pth) for s, pth in zip(g.sequence_id, g.path)]
    sc = [x for x in sc if x[0] > 0.6] or sc
    r = np.random.default_rng(seed); x = sc[int(r.integers(len(sc)))]
    return int(x[1]), x[2]
ex = {}
for name, df, pid, seed in (("train T2 signer 4", t2, P[4], 1), ("test T2 signer 4", test[test.task_type == "recognition"], P[4], 2),
                            ("train T1 signer 7", t1, P[7], 3), ("test T1 signer 7", test[test.task_type == "translation"], P[7], 4)):
    sid, pth = pick(df, pid, seed); ex[name] = dict(sid=sid, raw=rawclip(pth), cache=cache[sid])
D["examples"] = {k: dict(raw=v["raw"], cache=(v["cache"][0].astype(np.float32), v["cache"][1])) for k, v in ex.items()}
# repaired versions of the test T2 example (cache units)
sid = ex["test T2 signer 4"]["sid"]; tdf = test[test.sequence_id == sid]
os.environ["NSL_SMOOTH"] = "1"
rep = {"raw cache": cache}
rep["shoulder repair"] = nsl.shoulder_repair(cache, t1, t2, tdf)
rep["+ smoothing"] = nsl.smooth_repair(rep["shoulder repair"], tdf)
z = nsl.zfix_repair(cache, tdf); rep["+ depth fix"] = nsl.smooth_repair(nsl.shoulder_repair(z, t1, t2, tdf), tdf)
rep["+ 3D de-yaw"] = nsl.shoulder_repair(nsl.deyaw_repair(nsl.smooth_repair(z, tdf), t1, t2, tdf), t1, t2, tdf)
D["repairs"] = {k: (v[sid][0].astype(np.float32), v[sid][1]) for k, v in rep.items()}
# ---- pose-model wrist vs hand-model wrist gap (cache units), per clip median
def gap(s):
    x, m = cache[int(s)]; x = x.astype(np.float32); out = []
    for pj, hj in ((5, 7), (6, 28)):
        ok = m[:, pj] & m[:, hj]
        if ok.any(): out.append(np.median(np.linalg.norm(x[ok, pj, :2] - x[ok, hj, :2], axis=1)))
    return np.mean(out) if out else np.nan
smp = lambda df, n=300: df.sequence_id.sample(min(n, len(df)), random_state=0)
D["wristgap"] = {"train": np.array([gap(s) for s in smp(pd.concat([t1, t2]))]), "test": np.array([gap(s) for s in test.sequence_id])}
# ---- yaw per clip, main signers
D["yaw"] = {}
for nm, df, tdf_ in (("signer 4 T2", t2, test[test.task_type == "recognition"]), ("signer 7 T1", t1, test[test.task_type == "translation"])):
    pid = P[4] if "4" in nm else P[7]
    D["yaw"][nm] = {"train": np.array([v for v in (nsl._face_yaw(*cache[int(s)]) for s in smp(df[df.participant_id == pid])) if v is not None]),
                    "test": np.array([v for v in (nsl._face_yaw(*cache[int(s)]) for s in tdf_.sequence_id[tdf_.participant_id == pid]) if v is not None])}
# ---- jitter structure function D(k): face shape (centred), cache units / face height proxy
def Dk(ids, ks=(1, 2, 3, 4, 6, 8)):
    acc = {k: [] for k in ks}
    for s in ids:
        x, m = cache[int(s)]; fm = m[:, 49:77].all(1); f = x[fm][:, 49:77, :2].astype(np.float32)
        if len(f) < 10: continue
        f = f - f.mean(1, keepdims=True); fh = np.median(np.ptp(f[..., 1], 1)) + 1e-6
        for k in ks: acc[k].append(np.abs(f[k:] - f[:-k]).mean() / fh)
    return np.array(ks), np.array([np.median(acc[k]) for k in ks])
D["Dk"] = {}
for nm, df, tdf_, pid in (("signer 4 T2", t2, test[test.task_type == "recognition"], P[4]), ("signer 7 T1", t1, test[test.task_type == "translation"], P[7])):
    D["Dk"][nm] = {"train": Dk(smp(df[df.participant_id == pid], 150)), "test": Dk(tdf_.sequence_id[tdf_.participant_id == pid]),
                   "test smoothed": None}
    sm = nsl.smooth_repair(cache, tdf_[tdf_.participant_id == pid]); bak = dict(cache)
    cache.update({int(s): sm[int(s)] for s in tdf_.sequence_id[tdf_.participant_id == pid]})
    D["Dk"][nm]["test smoothed"] = Dk(tdf_.sequence_id[tdf_.participant_id == pid]); cache.clear(); cache.update(bak)
# ---- raw depth (z): wrist z and per-frame face mean z, train vs test (sampled frames)
def zstats(paths):
    wz, fz = [], []
    for p in paths:
        r = rawclip(p)
        for h in ("left_hand", "right_hand"):
            pr = np.abs(r[h]).sum((1, 2)) > 0
            if pr.any(): wz.append(r[h][pr, 0, 2][::5])
        pr = np.abs(r["face"]).sum((1, 2)) > 0
        if pr.any(): fz.append(r["face"][pr, :, 2].mean(1)[::5])
    return np.concatenate(wz), np.concatenate(fz)
trp = pd.concat([t1, t2]).sample(200, random_state=0).path
D["z"] = {"train": zstats(trp), "test": zstats(test.path)}
# ---- raw hand positions in the image (signer 7 T1) and raw coordinate percentiles by group
def handpos(paths):
    pts = []
    for p in paths:
        r = rawclip(p)
        for h in ("left_hand", "right_hand"):
            pr = np.abs(r[h]).sum((1, 2)) > 0
            if pr.any(): pts.append(r[h][pr][:, [0, 4, 8, 12, 16, 20], :2].reshape(-1, 2)[::3])
    return np.concatenate(pts)
D["handpos"] = {"train": handpos(t1.path[t1.participant_id == P[7]].sample(60, random_state=0)),
                "test": handpos(test.path[(test.participant_id == P[7]) & (test.task_type == "translation")])}
def grp(paths):
    acc = {g: [] for g in ("pose", "left_hand", "right_hand", "face")}
    for p in paths:
        r = rawclip(p)
        for g in acc:
            v = r[g].reshape(-1, 3); v = v[np.abs(v).sum(1) > 0]
            if len(v): acc[g].append(v[:: max(1, len(v) // 300)])
    return {g: np.concatenate(v) for g, v in acc.items()}
D["coords"] = {"train": grp(trp), "test": grp(test.path)}
# ---- PCA of T2-model embeddings, signer 4 T2 train vs test (X20 inputs vs depth fix)
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    n = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval(); nets.append(n)
def emb(c, ids):
    with torch.no_grad():
        e = sum(nsl.predict(n, nsl.mask_pose(c), ids, nsl.L_T2)[2] for n in nets) / len(nets)
    return e / np.linalg.norm(e, axis=1, keepdims=True)
tr4 = [int(s) for s in t2.sequence_id[t2.participant_id == P[4]]]; te4df = test[(test.participant_id == P[4]) & (test.task_type == "recognition")]
te4 = [int(s) for s in te4df.sequence_id]
sh = nsl.shoulder_repair(cache, t1, t2, test); zf = nsl.shoulder_repair(nsl.zfix_repair(cache, test), t1, t2, test)
Etr = emb(cache, tr4); pca = PCA(10).fit(Etr)
D["pca"] = {"evr": pca.explained_variance_ratio_, "train": pca.transform(Etr)[:, :10],
            "test X20 inputs": pca.transform(emb(sh, te4))[:, :10], "test + depth fix": pca.transform(emb(zf, te4))[:, :10]}
# ---- model parameter counts per encoder
pc = {}
for arch, ang in (("convtf", False), ("gru", True), ("conformer", True), ("tcn", True), ("stgcn", False)):
    nsl.CFG["arch"] = arch; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + (30 if ang else 0)
    try:
        n = nsl.Net(len(sign_list), len(vocab_index)); pc[arch] = (sum(p.numel() for p in n.parameters()), nsl.DIN)
    except Exception as e:
        pc[arch] = (None, str(e)[:60])
nsl.CFG["arch"] = "convtf"
D["params"] = pc; D["n_sign"], D["n_word"] = len(sign_list), len(vocab_index)
pickle.dump(D, open(os.path.join(os.environ["NSL_WORK"], "viz_data.pkl"), "wb"))
print("saved; params:", {k: v[0] for k, v in pc.items()}, "| DIN", nsl.NJ * 3 * 2 + 42 * 3 + 4)
