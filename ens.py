import os
"""Ensemble saved full models (any epochs/seeds) into one submission; no retraining.

Usage: python ens.py --models a.pt b.pt ... --t2-mode knn+assign --tau 1 --out work/x.csv [--tta]
T2: per-model class scores (each kNN in its own embedding space) are averaged; T1: word logits averaged, then MBR.
Prints aggregates only (NDA).
"""
import argparse

import numpy as np
import pandas as pd
import torch

import nsl

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=[], help="models used for both tasks")
ap.add_argument("--t2-mode", default="knn+assign")
ap.add_argument("--tau", type=float, default=1.0)
ap.add_argument("--gamma", type=float, default=1.0, help="D25 T1 (default 1 = adopted rule; 0 = old): divide each candidate's summed word logits by its word count**gamma")
ap.add_argument("--tta", action="store_true")
ap.add_argument("--cos", action="store_true", help="models were trained with the D24 cosine head")
ap.add_argument("--dtw", type=float, default=0.0, help="D36: weight of angle-feature DTW re-ranking for T2 (2 = OOF best; 0 = off)")
ap.add_argument("--t1-dtw", type=float, default=0.0, help="D37: weight of angle-DTW to training phrase clips in T1 retrieval (0.25 = OOF best, L=64; 0 = off)")
ap.add_argument("--dtw-palm", type=float, default=0.0, help="D36b: append palm normals to the T2 DTW features with this weight (2 = OOF best with --dtw 4; 0 = off)")
ap.add_argument("--dtw-noelbow", action="store_true", help="D36b: drop the elbow angles from the T2 DTW features (OOF best with --dtw-palm 2 --dtw 4)")
ap.add_argument("--dtw-spread", action="store_true", help="D36b: add finger-spread angles to the palm DTW features (needs --dtw-palm)")
ap.add_argument("--same-pen", type=float, default=0.0, help="D38: penalty on gallery clips by the query's own signer (participant_id; OOF best 1.0 with palm DTW; 0 = off)")
ap.add_argument("--t2-only-models", nargs="*", default=[], help="D32: models used for T2 only (e.g. ASL-pretrained; user rule: ASL weights for recognition only); never enter T1")
ap.add_argument("--t1-only-models", nargs="*", default=[], help="models used for T1 only (never T2), e.g. to keep T1 = A+B+D while T2 = D+C")
ap.add_argument("--t1-dtw-kind", default="base", choices=["base", "palm", "spread"], help="17 Dec: T1 DTW angle features (t1_cv.py: spread+trim best, 0.1333 vs base 0.1314)")
ap.add_argument("--t1-dtw-trim", nargs="?", const="pose", default=None, choices=["pose", "hand"], help="17 Dec: cut idle frames before T1 DTW (bare flag = pose wrists; 19 Dec: hand = hand-model wrists, see nsl.trim_hand)")
ap.add_argument("--dtw-trim", action="store_true", help="Final: cut idle frames before T2 DTW matching")
ap.add_argument("--extra-gallery", default=None, help="19 Dec: JSON from mine_t1.py ([t1_sid, start, end, sign, dist]); adds those T1 sentence-clip windows as extra T2 gallery clips")
ap.add_argument("--extra-maxdist", type=float, default=2.5, help="19 Dec: keep mined windows with DTW distance below this (control: true 20%% vs wrong-sentence 7%% at 2.5)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
nsl.ABL["tta"] = a.tta
nsl.CFG["cos"] = a.cos
base, assign = a.t2_mode.split("+")[0], a.t2_mode.endswith("+assign")
nsl.ABL["trim"] = False  # trimming is per model here ("@trim") and --dtw-trim, not NSL_TRIM
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
trimmed = dict(cache)
for x in [*t2.sequence_id, *test.sequence_id[test.task_type == "recognition"]]:
    trimmed[int(x)] = nsl.trim_idle(*cache[int(x)])
t2_all = [(int(r.sequence_id), sign_index[r.sign]) for r in t2.itertuples()]
dtw_src = trimmed if a.dtw_trim else cache
if os.environ.get("NSL_DTW_DEYAW") == "1":  # 19 Dec: T2 DTW queries de-yawed (test cameras turned 24-37 deg rotate the palm normals); embeddings untouched
    os.environ["NSL_DEYAW_TASK"] = "t2"; _dy = nsl.deyaw_repair(cache, t1, t2, test); dtw_src = dict(dtw_src)
    for x in test.sequence_id[test.task_type == "recognition"]:
        dtw_src[int(x)] = nsl.trim_idle(*_dy[int(x)]) if a.dtw_trim else _dy[int(x)]
g_pid = list(t2.participant_id.values)
if a.extra_gallery:  # 19 Dec: mined T1 windows get negative ids; raw window for both cache and trimmed (already tight)
    import json as _json
    p1 = dict(zip(t1.sequence_id.astype(int), t1.participant_id.values))
    ex = [e for e in _json.load(open(a.extra_gallery)) if e[4] < a.extra_maxdist and e[3] in sign_index]
    for k, (sid, s0, e0, w, _) in enumerate(ex):
        x, m = cache[int(sid)]
        cache[-(k + 1)] = trimmed[-(k + 1)] = (x[s0:e0], m[s0:e0])
        t2_all.append((-(k + 1), sign_index[w]))
        g_pid.append(p1[int(sid)])
    print(f"extra gallery: {len(ex)} mined windows, {len({e[3] for e in ex})} signs", flush=True)
tr_lab = np.array([i for _, i in t2_all])
te2, te1 = test[test.task_type == "recognition"], test[test.task_type == "translation"]
S = np.zeros((len(te2), len(sign_list)))
if a.dtw:
    import dtw_t2
    dist = dtw_t2.dtw_distances(dtw_src, list(te2.sequence_id), [x for x, _ in t2_all], palm=a.dtw_palm, elbow=not a.dtw_noelbow, spread=a.dtw_spread)
W = np.zeros((len(te1), len(vocab_index)))
n_t2 = len(a.models) + len(a.t2_only_models)
n_t1 = len(a.models) + len(a.t1_only_models)
for spec in a.models + a.t2_only_models + a.t1_only_models:  # D40: "model.pt@angles,noface,gru" = model trained with those feature flags and that --arch (default convtf)
    t1_ok = spec in a.models or spec in a.t1_only_models
    t2_ok = spec not in a.t1_only_models
    f, _, opts = spec.partition("@")
    opts = set(opts.split(",")) - {""}
    assert opts <= {"angles", "noface", "trim", "d384", "nopose", "cos", "yaw", "y40", *nsl.BACKBONES}, f"unknown model option {opts}"
    nsl.CFG["arch"] = next(iter(opts & set(nsl.BACKBONES)), "convtf")
    nsl.CFG["cos"] = a.cos or "cos" in opts  # 19 Dec: per-model CosFace head tag ("model.pt@nopose,cos")
    nsl.ABL["angles"], nsl.ABL["no_face"] = "angles" in opts, "noface" in opts
    nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + (30 if "angles" in opts else 0)
    model = nsl.Net(len(sign_list), len(vocab_index), **({"d": 384} if "d384" in opts else {})).to(nsl.DEV)
    t2c = trimmed if "trim" in opts else cache
    c1 = cache
    if "nopose" in opts:  # 18 Dec: model trained with NSL_NOPOSE=1 (pose nose/elbows/wrists masked); DTW/trim keep full landmarks
        t2c, c1 = nsl.mask_pose(t2c), nsl.mask_pose(cache)
    sd, ms = torch.load(f, map_location="cpu"), model.state_dict()
    if not t1_ok:  # 19 Dec: T2-only models trained on filtered T1 data (NSL_DROPSIG) have a smaller word head; it is unused for T2
        sd = {k: v for k, v in sd.items() if not (k.startswith("word.") and v.shape != ms[k].shape)}
    model.load_state_dict(sd, strict=len(sd) == len(ms))
    model.eval()
    if t2_ok:
        sl, _, em = nsl.predict(model, t2c, [int(x) for x in te2.sequence_id], nsl.L_T2)
        _, _, em_tr = nsl.predict(model, t2c, [x for x, _ in t2_all], nsl.L_T2)
    if t1_ok:
        _, wl, _ = nsl.predict(model, c1, [int(x) for x in te1.sequence_id], nsl.L_T1)
    if t2_ok and a.dtw:
        same = (np.asarray(te2.participant_id.values, dtype=object)[:, None]
                == np.asarray(g_pid, dtype=object)[None, :]).astype(np.float32)
        S += dtw_t2.fused_class_scores(em, em_tr, tr_lab, len(sign_list), dist, a.dtw, same, a.same_pen) / n_t2 * (float(os.environ.get("NSL_Y40_W", os.environ.get("NSL_YAW_W", "1"))) if "y40" in opts else float(os.environ.get("NSL_YAW_W", "1")) if "yaw" in opts else float(os.environ.get("NSL_STD_W", "1")))  # 19 Dec (Linux): per-group weights std / yaw(25) / y40  # 19 Dec (Mac): weight of yaw-augmented T2 models (tag @...,yaw)
    elif t2_ok:
        S += nsl.class_scores(sl, em, em_tr, tr_lab, len(sign_list))[base] / n_t2
    if t1_ok:
        W += wl / n_t1
nsl.ABL["angles"], nsl.ABL["no_face"] = False, False  # D40: restore defaults after per-model feature options
nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4
if os.environ.get("NSL_HANDSIG"):  # 19 Dec (approaches 1/2/4): hand-curve path / PCA-codeword hist+Jaccard re-rank, "kind:lambda" kind in path|pcajac|all
    import hand_sig as H
    from sklearn.decomposition import PCA
    from sklearn.cluster import MiniBatchKMeans
    kind, *lams = os.environ["NSL_HANDSIG"].split(":"); lam = float(lams[0])  # "mix:l2:l1" = l2 * PCA-hist/Jaccard + l1 * curve (x29_cv.py)
    gid = [x for x, _ in t2_all]; rot = os.environ.get("NSL_HANDSIG_ROT", "none"); GF = [H.clip_feats(*cache[x], rot=rot) for x in gid]; QF = [H.clip_feats(*cache[int(x)], rot=rot) for x in te2.sequence_id]  # 19 Dec: rot = hand frame for the codebook (path unaffected)
    def zr(D):
        D = np.where(np.isfinite(D), D, np.nan); return np.nan_to_num((D - np.nanmean(D, 1, keepdims=True)) / (np.nanstd(D, 1, keepdims=True) + 1e-6), nan=0.0)
    def to_class(Dc):
        out = np.full((Dc.shape[0], len(sign_list)), np.inf)
        for j, c in enumerate(tr_lab):
            out[:, c] = np.minimum(out[:, c], Dc[:, j])
        return out
    has = np.isin(np.arange(len(sign_list)), tr_lab); Zs = []
    if kind in ("path", "all", "mix"):
        P = lambda F: F["path"].ravel() if F else np.zeros(2 * H.L)
        gP, qP = np.stack([P(F) for F in GF]), np.stack([P(F) for F in QF])
        Zs.append(zr(np.where(has, to_class(((qP[:, None] - gP[None]) ** 2).sum(-1)), np.nan)))
    if kind in ("pcajac", "all", "mix"):
        fr = np.concatenate([F["shape"][::3] for F in GF if F is not None]); pca = PCA(16, random_state=0).fit(fr)
        km = {k: MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(pca.transform(fr)) for k in (32, 64)}
        hist = lambda F, k: np.full(k, 1.0 / k) if F is None else np.bincount(km[k].predict(pca.transform(F["shape"])), minlength=k) / len(F["shape"])
        gH = {k: np.stack([hist(F, k) for F in GF]) for k in km}; qH = {k: np.stack([hist(F, k) for F in QF]) for k in km}
        hi = 1 - np.minimum(qH[64][:, None], gH[64][None]).sum(-1)
        qs, gs = qH[32] > 0.05, gH[32] > 0.05
        jc = 1 - (qs[:, None] & gs[None]).sum(-1) / np.maximum((qs[:, None] | gs[None]).sum(-1), 1)
        Zs += [zr(np.where(has, to_class(hi), np.nan)), zr(np.where(has, to_class(jc), np.nan))]
    Zc = sum(Zs) / len(Zs)
    if kind == "mix":
        Zc = float(lams[0]) * (Zs[1] + Zs[2]) / 2 + float(lams[1]) * Zs[0]; lam = 1.0
    S = S - lam * Zc * np.std(S[:, has], 1, keepdims=True)
    print(f"NSL_HANDSIG {kind} lam {lam}: {len(Zs)} signals, gallery feats missing {sum(F is None for F in GF)}, test missing {sum(F is None for F in QF)}", flush=True)
t2_pred = [sign_list[i] for i in nsl.decide(S, assign)]
B = nsl.bank_word_matrix(bank, vocab_index)
B = B / np.maximum(B.sum(1, keepdims=True), 1) ** a.gamma
if a.t1_dtw:  # D37: s_c + lam * std_row(s) * zrow(-min DTW to the training clips of phrase c)
    import dtw_t2
    tr1 = [(int(r.sequence_id), r.phrase) for r in t1.itertuples()]
    kw = {"base": dict(), "palm": dict(palm=True), "spread": dict(palm=True, elbow=False, spread=True)}[a.t1_dtw_kind]
    get = {None: lambda x: cache[x], "pose": lambda x: nsl.trim_idle(*cache[x]), "hand": lambda x: nsl.trim_hand(*cache[x])}[a.t1_dtw_trim]
    G = np.stack([dtw_t2.angle_feats(*get(x), L=64, **kw) for x, _ in tr1])
    Q = np.stack([dtw_t2.angle_feats(*get(int(x)), L=64, **kw) for x in te1.sequence_id])
    sd = G.std((0, 1), keepdims=True) + 1e-6
    Dq = np.stack([dtw_t2.dtw_many(q, G / sd) for q in Q / sd])
    col = {p: k for k, p in enumerate(bank)}
    dc = np.full((len(te1), len(bank)), np.inf, np.float32)
    for j, (_, ph) in enumerate(tr1):
        np.minimum(dc[:, col[ph]], Dq[:, j], out=dc[:, col[ph]])
    s = (W @ B.T) / max(a.tau, 1e-6)
    s = s + a.t1_dtw * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    s = s - s.max(1, keepdims=True)
    P = np.exp(s)
    P /= P.sum(1, keepdims=True)
    t1_pred = [bank[c] for c in (P @ nsl.utility_matrix(bank).T).argmax(1)]
else:
    t1_pred = [bank[c] for c in nsl.mbr_decode(W, B, nsl.utility_matrix(bank), a.tau)]
pred = dict(zip(te2.sequence_id, t2_pred)) | dict(zip(te1.sequence_id, t1_pred))
sub = pd.DataFrame({"sequence_id": test.sequence_id, "task_type": test.task_type, "prediction": test.sequence_id.map(pred)})
assert len(sub) == len(test) and sub.prediction.notna().all() and (sub.prediction.str.len() > 0).all()
assert sub[sub.task_type == "recognition"].prediction.isin(sign_index).all()
sub.to_csv(a.out, index=False, encoding="utf-8")
print(f"wrote {a.out}: {len(sub)} rows from {len(a.models)} models (+{len(a.t2_only_models)} T2-only, +{len(a.t1_only_models)} T1-only); T2 {a.t2_mode}, tau {a.tau}, gamma {a.gamma}, tta {a.tta}, dtw {a.dtw} (palm {a.dtw_palm}, noelbow {a.dtw_noelbow}, spread {a.dtw_spread}, same-pen {a.same_pen}), t1-dtw {a.t1_dtw} ({a.t1_dtw_kind}{', trim ' + a.t1_dtw_trim if a.t1_dtw_trim else ''}); "
      f"distinct T2 {sub[sub.task_type == 'recognition'].prediction.nunique()}, distinct T1 {sub[sub.task_type == 'translation'].prediction.nunique()}")
