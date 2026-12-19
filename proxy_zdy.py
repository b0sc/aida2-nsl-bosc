"""19 Dec: label-free check of the test z-convention fix (aggregates only, NDA). 6 no-pose T2 models: T2 test queries vs T2 gallery and
T1 test clips vs T1 training clips (mean top-1 centred cosine), plus kNN/DTW top-1 agreement on T2; control = wrong way (k=-1)."""
import os, numpy as np, torch, nsl, dtw_t2
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
os.environ["NSL_SMOOTH"] = "1"
def pipe(zk, deyaw_frac=None):
    c = nsl.zfix_repair(raw, test, zk) if zk else raw
    c = nsl.smooth_repair(c, test)
    if deyaw_frac is not None:
        os.environ["NSL_DEYAW_FRAC"] = str(deyaw_frac); c = nsl.deyaw_repair(c, t1, t2, test)
    return nsl.shoulder_repair(c, t1, t2, test)
V = {"current (shoulder)": nsl.shoulder_repair(raw, t1, t2, test), "X23 (smooth+sh)": pipe(0), "zfix+smooth+sh": pipe(1.0),
     "zfix+smooth+deyaw 1": pipe(1.0, 1.0), "zfix+smooth+deyaw .5": pipe(1.0, 0.5), "control deyaw -1": pipe(1.0, -1.0)}
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]; te1 = [int(s) for s in test.sequence_id[test.task_type == "translation"]]
gal = [int(s) for s in t2.sequence_id]; t1s = [int(s) for s in t1.sequence_id]; glab = np.array([sign_index[s] for s in t2.sign])
trim = {s: nsl.trim_idle(*raw[s]) for s in te2 + gal}
dtw_top = glab[dtw_t2.dtw_distances(trim, te2, gal, palm=2.0, elbow=False, spread=True).argmin(1)]
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    n = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval(); nets.append(n)
def emb(c, sids, L):
    with torch.no_grad():
        return sum(nsl.predict(n, nsl.mask_pose(c), sids, L)[2] for n in nets) / len(nets)
def unit(A, mu): A = A - mu; return A / np.linalg.norm(A, axis=1, keepdims=True)
G = emb(raw, gal, nsl.L_T2); mu = G.mean(0, keepdims=True); Gn = unit(G, mu)
G1 = emb(raw, t1s, nsl.L_T1); mu1 = G1.mean(0, keepdims=True); G1n = unit(G1, mu1)
tops = {}
for name, c in V.items():
    C = unit(emb(c, te2, nsl.L_T2), mu) @ Gn.T; tops[name] = glab[C.argmax(1)]
    C1 = unit(emb(c, te1, nsl.L_T1), mu1) @ G1n.T
    print(f"[{name:20s}] T2 top-1 cos {C.max(1).mean():.3f} | kNN==DTW {np.mean(tops[name] == dtw_top):.3f} | DTW sign in kNN top-10 {np.mean([dtw_top[i] in glab[np.argsort(-C[i])[:10]] for i in range(len(te2))]):.3f} | T1 top-1 cos {C1.max(1).mean():.3f}", flush=True)
print("T2 kNN top-1 changed vs current:", {k: int(np.sum(v != tops["current (shoulder)"])) for k, v in tops.items()})
