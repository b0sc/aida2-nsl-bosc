"""19 Dec: label-free check of deyaw_repair on the real TEST T2 clips (aggregates only, NDA). Self-check: test yaw + face_wh
after de-yaw. Proxy: mean top-1 centred cosine to the gallery and kNN/DTW top-1 agreement, 6 no-pose T2 models; control =
rotation the wrong way (frac -1)."""
import os, numpy as np, torch, nsl, dtw_t2
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
V = {"raw": raw, "shoulder (X20)": nsl.shoulder_repair(raw, t1, t2, test)}
os.environ["NSL_DEYAW_MODE"] = "global"
for fr in ("1", "0.5", "-1"):
    os.environ["NSL_DEYAW_FRAC"] = fr; dy = nsl.deyaw_repair(raw, t1, t2, test)
    V[f"global {fr} + shoulder"] = nsl.shoulder_repair(dy, t1, t2, test)
    if fr == "1": V["deyaw 1 only"] = dy
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]
for name in ("raw", "deyaw 1 only"):
    c = V[name]; yy = [nsl._face_yaw(*c[s]) for s in te2]; F = []
    for s in te2:
        x, m = c[s]; fm = m[:, 49:77].all(1)
        if fm.sum() >= 3: f = x[fm][:, 49:77].astype(np.float32); F.append(np.median(np.ptp(f[..., 0], 1) / (np.ptp(f[..., 1], 1) + 1e-6)))
    print(f"[self-check {name}] test T2 |yaw| median {np.nanmedian(np.abs([v for v in yy if v is not None])):.1f} deg, face_wh {np.median(F):.3f}", flush=True)
gal = [int(s) for s in t2.sequence_id]; glab = np.array([sign_index[s] for s in t2.sign])
trim = {s: nsl.trim_idle(*raw[s]) for s in te2 + gal}
dtw_top = glab[dtw_t2.dtw_distances(trim, te2, gal, palm=2.0, elbow=False, spread=True).argmin(1)]
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    net = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); net.load_state_dict(torch.load(f, map_location="cpu")); net.eval(); nets.append(net)
def emb(cache, sids):
    with torch.no_grad():
        return sum(nsl.predict(n, nsl.mask_pose(cache), sids, nsl.L_T2)[2] for n in nets) / len(nets)
G = emb(raw, gal); mu = G.mean(0, keepdims=True); Gn = (G - mu) / np.linalg.norm(G - mu, axis=1, keepdims=True)
tops = {}
for name, c in V.items():
    Q = emb(c, te2); Qn = (Q - mu) / np.linalg.norm(Q - mu, axis=1, keepdims=True); C = Qn @ Gn.T; tops[name] = glab[C.argmax(1)]
    print(f"[{name:22s}] mean top-1 cos {C.max(1).mean():.3f} | kNN top-1 == DTW top-1 {np.mean(tops[name] == dtw_top):.3f} | DTW sign in kNN top-10 {np.mean([dtw_top[i] in glab[np.argsort(-C[i])[:10]] for i in range(len(te2))]):.3f}", flush=True)
print("kNN top-1 changed vs X20 shoulder:", {k: int(np.sum(v != tops["shoulder (X20)"])) for k, v in tops.items()})
