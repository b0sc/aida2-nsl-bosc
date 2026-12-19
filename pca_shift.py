"""19 Dec: PCA view of the train->test shift (aggregates only, NDA). Two feature spaces per clip:
 (E) mean 6-model no-pose T2 embedding (what kNN uses); (S) landmark summary = per-joint mean+std of hands/face/shoulders in cache units.
PCA fit on training clips. For the main T2 test signer (4) and main T1 test signer (7): explained variance, train-vs-test separability
(5-fold logistic AUC on top-10 PCs, same signer only; 0.5 = indistinguishable), and the share of the shift on each PC, for
raw / shoulder repair / +smooth / +zfix / +deyaw (full)."""
import os, numpy as np, pandas as pd, torch, nsl
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
P = sorted(set(t1.participant_id) | set(t2.participant_id) | set(test.participant_id)); S4, S7 = P[4], P[7]
sh = nsl.shoulder_repair(raw, t1, t2, test)
os.environ["NSL_SMOOTH"] = "1"; sm = nsl.smooth_repair(sh, test)
zf = nsl.smooth_repair(nsl.shoulder_repair(nsl.zfix_repair(raw, test), t1, t2, test), test)
dy = nsl.deyaw_repair(zf, t1, t2, test)
V = {"raw": raw, "shoulder": sh, "+smooth": sm, "+zfix": zf, "+deyaw": dy}
tr4 = [int(s) for s in t2.sequence_id[t2.participant_id == S4]]; te4 = [int(s) for s in test.sequence_id[(test.participant_id == S4) & (test.task_type == "recognition")]]
tr7 = [int(s) for s in t1.sequence_id[t1.participant_id == S7]]; te7 = [int(s) for s in test.sequence_id[(test.participant_id == S7) & (test.task_type == "translation")]]
allt = [int(s) for s in pd.concat([t1, t2]).sequence_id]
models = [f"runs/kout/{k}/work{w}/model_seed0.pt" for k in ("rnpa", "rnpb") for w in (0, 1, 2)]
nsl.ABL["angles"] = False; nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
nets = []
for f in models:
    n = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval(); nets.append(n)
def emb(c, sids, L):
    with torch.no_grad():
        e = sum(nsl.predict(n, nsl.mask_pose(c), sids, L)[2] for n in nets) / len(nets)
    return e / np.linalg.norm(e, axis=1, keepdims=True)
J = list(range(1, 3)) + list(range(7, 77))
def summ(c, sids):
    out = []
    for s in sids:
        x, m = c[s]; x = x.astype(np.float32)[:, J]; mm = m[:, J][..., None]
        cnt = np.maximum(mm.sum(0), 1); mu = (x * mm).sum(0) / cnt; sd = np.sqrt((((x - mu) ** 2) * mm).sum(0) / cnt)
        out.append(np.concatenate([mu.ravel(), sd.ravel()]))
    return np.array(out)
def report(space, fit_tr, tr, te_by_var, tag):
    pca = PCA(20).fit(fit_tr); ev = pca.explained_variance_ratio_
    print(f"\n== {space}, {tag}: PCA on training clips, explained variance PC1-5 {np.round(ev[:5], 3).tolist()}, top-10 cumulative {ev[:10].sum():.2f}")
    Ztr = pca.transform(tr)[:, :10]
    for name, te in te_by_var.items():
        Zte = pca.transform(te)[:, :10]; X = np.r_[Ztr, Zte]; y = np.r_[np.zeros(len(Ztr)), np.ones(len(Zte))]
        auc = cross_val_score(LogisticRegression(max_iter=2000, class_weight="balanced"), X, y, cv=5, scoring="roc_auc").mean()
        d = (Zte.mean(0) - Ztr.mean(0)) / (Ztr.std(0) + 1e-9); share = d ** 2 / (d ** 2).sum()
        top = np.argsort(-share)[:3]
        print(f"[{name:9s}] train-vs-test AUC {auc:.3f} | shift size |d| {np.linalg.norm(d):.2f} sd | biggest on PC{top[0]+1} ({share[top[0]]:.0%}), PC{top[1]+1} ({share[top[1]]:.0%}), PC{top[2]+1} ({share[top[2]]:.0%})", flush=True)
rng = np.random.default_rng(0); fit_ids = list(rng.choice(allt, 800, replace=False))
report("EMBEDDING (T2 models)", emb(raw, fit_ids, nsl.L_T2), emb(raw, tr4, nsl.L_T2), {k: emb(c, te4, nsl.L_T2) for k, c in V.items()}, f"signer 4 T2 (train {len(tr4)} vs test {len(te4)})")
report("EMBEDDING (T2 models)", emb(raw, fit_ids, nsl.L_T1), emb(raw, tr7, nsl.L_T1), {k: emb(c, te7, nsl.L_T1) for k, c in V.items()}, f"signer 7 T1 (train {len(tr7)} vs test {len(te7)})")
report("LANDMARK SUMMARY", summ(raw, fit_ids), summ(raw, tr4), {k: summ(c, te4) for k, c in V.items()}, "signer 4 T2")
report("LANDMARK SUMMARY", summ(raw, fit_ids), summ(raw, tr7), {k: summ(c, te7) for k, c in V.items()}, "signer 7 T1")
