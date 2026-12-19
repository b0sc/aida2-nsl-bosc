"""19 Dec: label-free check of temporal smoothing on TEST clips (aggregates only, NDA). T2: mean top-1 centred cosine (6 no-pose models)
and mean nearest-gallery DTW (palm 2, de-yawed queries); T1: mean nearest T1-train DTW (base angles, hand trim). Control: extra noise."""
import os, numpy as np, torch, nsl, dtw_t2
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
base = nsl.shoulder_repair(raw, t1, t2, test)
os.environ["NSL_DEYAW_TASK"] = "both"
V = {}
for sg in ("0", "1", "1.5", "2.5"):
    os.environ["NSL_SMOOTH"] = sg; V[f"smooth {sg}"] = nsl.smooth_repair(base, test) if sg != "0" else base
rng = np.random.default_rng(0); ctrl = dict(base)
for s in test.sequence_id:
    x, m = base[int(s)]; x = x.astype(np.float32) + rng.normal(0, 0.02, x.shape).astype(np.float32); x[~m] = 0; ctrl[int(s)] = (x.astype(np.float16), m)
V["control +noise"] = ctrl
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]; te1 = [int(s) for s in test.sequence_id[test.task_type == "translation"]]
gal = [int(s) for s in t2.sequence_id]; t1s = [int(s) for s in t1.sequence_id]
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    n = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval(); nets.append(n)
def emb(c, sids):
    with torch.no_grad():
        return sum(nsl.predict(n, nsl.mask_pose(c), sids, nsl.L_T2)[2] for n in nets) / len(nets)
G = emb(raw, gal); mu = G.mean(0, keepdims=True); Gn = (G - mu) / np.linalg.norm(G - mu, axis=1, keepdims=True)
for name, c in V.items():
    Q = emb(c, te2); Qn = (Q - mu) / np.linalg.norm(Q - mu, axis=1, keepdims=True); cos = (Qn @ Gn.T).max(1).mean()
    dy = nsl.deyaw_repair(c, t1, t2, test)
    q2 = {s: nsl.trim_idle(*dy[s]) for s in te2} | {s: nsl.trim_idle(*raw[s]) for s in gal}
    d2 = np.sort(dtw_t2.dtw_distances(q2, te2, gal, palm=2.0, elbow=False, spread=True), 1)
    q1 = {s: nsl.trim_hand(*c[s]) for s in te1} | {s: nsl.trim_hand(*raw[s]) for s in t1s}
    d1 = np.sort(dtw_t2.dtw_distances(q1, te1, t1s), 1)
    print(f"[{name:15s}] T2 top-1 cos {cos:.3f} | T2 nearest DTW {d2[:, 0].mean():.4f} | T1 nearest DTW {d1[:, 0].mean():.4f} (5-nn {d1[:, :5].mean():.4f})", flush=True)
