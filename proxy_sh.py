"""19 Dec: label-free check of shoulder_repair on the real TEST clips (aggregates only, NDA).
(1) agreement of model-kNN top-1 sign with translation-invariant angle-DTW top-1 sign, (2) mean top-1 centred cosine to the gallery,
for raw / repaired / random-shift control, with 6 no-pose T2 models (X15 members)."""
import numpy as np, torch, nsl, dtw_t2
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
fix = nsl.shoulder_repair(raw, t1, t2, test)
rng = np.random.default_rng(0); ctrl = dict(raw)
for sid in test.sequence_id:  # control: same-size shift in a random direction
    x, m = raw[int(sid)]; d0 = np.asarray(fix[int(sid)][0][:, 7:, :2], np.float32) - np.asarray(x[:, 7:, :2], np.float32)
    mag = np.median(np.linalg.norm(d0[m[:, 7:]], axis=-1)) if m[:, 7:].any() else 0
    a = rng.uniform(0, 2 * np.pi); x = x.astype(np.float32).copy(); x[:, 7:, :2] += mag * np.array([np.cos(a), np.sin(a)], np.float32); x[~m] = 0
    ctrl[int(sid)] = (x.astype(np.float16), m)
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]
gal = [int(s) for s in t2.sequence_id]; glab = np.array([sign_index[s] for s in t2.sign])
trim = {s: nsl.trim_idle(*raw[s]) for s in te2 + gal}
d = dtw_t2.dtw_distances(trim, te2, gal, palm=2.0, elbow=False, spread=True)
dtw_top = glab[d.argmin(1)]
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
def emb(cache, sids):
    out = 0
    for f in models:
        net = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); net.load_state_dict(torch.load(f, map_location="cpu")); net.eval()
        with torch.no_grad():
            e = nsl.predict(net, nsl.mask_pose(cache), sids, nsl.L_T2)[2]
        out = out + e
    return out / len(models)
G = emb(raw, gal); mu = G.mean(0, keepdims=True); Gn = (G - mu) / np.linalg.norm(G - mu, axis=1, keepdims=True)
res = {}
for name, c in (("raw", raw), ("repaired", fix), ("random-shift control", ctrl)):
    Q = emb(c, te2); Qn = (Q - mu) / np.linalg.norm(Q - mu, axis=1, keepdims=True); C = Qn @ Gn.T
    knn_top = glab[C.argmax(1)]
    fused = dtw_t2.zrow(C) - 2 * dtw_t2.zrow(d); fus_top = glab[fused.argmax(1)]
    res[name] = fus_top
    print(f"[{name:20s}] kNN top-1 == DTW top-1: {np.mean(knn_top == dtw_top):.3f} | DTW sign in kNN top-10: {np.mean([dtw_top[i] in glab[np.argsort(-C[i])[:10]] for i in range(len(te2))]):.3f} | mean top-1 cos {C.max(1).mean():.3f}", flush=True)
print(f"fused predictions changed by repair: {np.sum(res['raw'] != res['repaired'])}/{len(te2)}; by control: {np.sum(res['raw'] != res['random-shift control'])}/{len(te2)}")
