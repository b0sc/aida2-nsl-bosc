"""19 Dec: training-free sign spotting for T1. Templates = T2 gallery clips whose label is a T1 word (hand-trimmed, hand-only angle
features); subsequence DTW (free start/end, template steps advance the sentence by 0-2 frames) inside each T1 clip.
(1) signal check: AUC of spot scores, in-phrase covered words vs other covered words; (2) T1 CV (X17-like posterior + spot bonus).
usage: NSL_DATA=... NSL_WORK=work python spot_cv.py T2DUMP T1DUMPS   (aggregates only, NDA)"""
import os, sys
import numpy as np
exec(open("fixcv.py").read().split("# ---- T2")[0])  # nsl, dtw_t2, t1, t2, bank, vocab_index, cache, trim_hand
W = nsl.metric._words; strip = lambda w: w.rstrip("।?!,.")
phr, sids = t1.phrase.values, t1.sequence_id.astype(int).values
labels = set(t2.sign); words = sorted({strip(w) for p in phr for w in W(p)} & labels)
widx = {w: i for i, w in enumerate(words)}
M = 16
LOC = float(os.environ.get("SPOT_LOC", "0")); SPEEDS = [float(v) for v in os.environ.get("SPOT_SPEEDS", "1").split(",")]
def feat(x, m, L):
    a = dtw_t2.angle_feats(x, m, L=L, palm=True, elbow=False, spread=True)
    if not LOC:
        return a
    xr, mr = nsl.resample(x.astype(np.float32), m, L)
    fc = np.where(mr[:, 49:77].all(1, keepdims=True), xr[:, 49:77, :2].mean(1), 0)   # face centre
    loc = []
    for w in (7, 28):  # hand wrists relative to the face centre, zero when missing
        loc.append(np.where((mr[:, w] & mr[:, 49:77].all(1))[:, None], xr[:, w, :2] - fc, 0))
    return np.concatenate([a, LOC * np.concatenate(loc, 1)], 1).astype(np.float32)
tmpl, tlab, tlen = [], [], []
for s, lab in zip(t2.sequence_id.astype(int), t2.sign):
    if lab in widx:
        x, m = trim_hand(*cache[s]); tmpl.append(feat(x, m, M)); tlab.append(widx[lab]); tlen.append(len(x))
tmpl, tlab = np.stack(tmpl), np.array(tlab); med = np.median(tlen)
sd = tmpl.reshape(-1, tmpl.shape[-1]).std(0) + 1e-6; T = tmpl / sd
print(f"[info] covered words {len(words)}, templates {len(tmpl)}, median trimmed template length {med:.0f}", flush=True)
cf = os.path.join(os.environ["NSL_WORK"], f"spot_S_loc{LOC}_sp{'-'.join(map(str, SPEEDS))}.npy")
if os.path.exists(cf):
    S = np.load(cf)
else:
    S = np.full((len(sids), len(words)), np.inf, np.float32)
    for r, s in enumerate(sids):
        x, m = cache[s]
        best = np.full(len(T), np.inf, np.float32)
        for sp in SPEEDS:
            n = max(M, int(round(len(x) / med * M * sp)))
            q = feat(x, m, n) / sd                                     # (n, d)
            C = ((T[:, :, None, :] - q[None, None]) ** 2).mean(-1)     # (K, M, n)
            D = C[:, 0].copy()
            for i in range(1, M):
                prev = np.minimum(D, np.minimum(np.pad(D[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf), np.pad(D[:, :-2], ((0, 0), (2, 0)), constant_values=np.inf)))
                D = C[:, i] + prev
            best = np.minimum(best, D.min(1) / M)
        np.minimum.at(S[r], tlab, best)
    np.save(cf, S)

# ---- in-fold span mining (SPOT_MINE=1): for each training sentence clip, locate each of its covered words with the dictionary
# templates (best subsequence-DTW end, speed 1) and cut an M-frame span as an extra template; validation clips are then scored
# against dictionary + spans mined from the OTHER folds only (no leakage).
if os.environ.get("SPOT_MINE") == "1":
    folds0 = np.load(sys.argv[2].split(",")[0])["folds"]
    Q = []
    for s_ in sids:
        x, m = cache[s_]; n = max(M, int(round(len(x) / med * M))); Q.append(feat(x, m, n) / sd)
    def sdtw(Tk, q):  # Tk (K,M,d) -> per-template best normalised cost and end index
        C = ((Tk[:, :, None, :] - q[None, None]) ** 2).mean(-1); D = C[:, 0].copy()
        for i in range(1, M):
            prev = np.minimum(D, np.minimum(np.pad(D[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf), np.pad(D[:, :-2], ((0, 0), (2, 0)), constant_values=np.inf)))
            D = C[:, i] + prev
        return D.min(1) / M, D.argmin(1)
    spans, slab, sclip = [], [], []
    for r in range(len(sids)):
        for k in {widx[strip(w)] for w in W(phr[r]) if strip(w) in widx}:
            ti = np.where(tlab == k)[0]; c, e = sdtw(T[ti], Q[r]); e = int(e[c.argmin()])
            st = max(0, e - M + 1); seg = Q[r][st:e + 1]
            if len(seg) < M: seg = np.concatenate([np.repeat(seg[:1], M - len(seg), 0), seg])
            spans.append(seg); slab.append(k); sclip.append(r)
    spans, slab, sclip = np.stack(spans), np.array(slab), np.array(sclip)
    print(f"[mine] {len(spans)} mined spans", flush=True)
    Sm = np.full_like(S, np.inf)
    for r in range(len(sids)):
        keep = folds0[sclip] != folds0[r]   # spans from other folds only
        c, _ = sdtw(spans[keep], Q[r]); np.minimum.at(Sm[r], slab[keep], c)
    zs = lambda A: -(A - A[np.isfinite(A)].mean()) / (A[np.isfinite(A)].std() + 1e-6)
    Sd = zs(np.where(np.isfinite(S), S, np.nan)); Smz = zs(np.where(np.isfinite(Sm), Sm, np.nan))
    MW = float(os.environ.get("SPOT_MW", "1"))
    comb = np.where(np.isnan(Smz), Sd, (Sd + MW * Smz) / (1 + MW))
    S = -np.nan_to_num(comb, nan=np.nanmin(comb))   # back to "cost" convention for the code below
Z = -(S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)   # higher = better match
inph = [{widx[strip(w)] for w in W(p) if strip(w) in widx} for p in phr]
aucs = []
for r in range(len(phr)):
    pos = list(inph[r]); neg = [k for k in range(len(words)) if k not in inph[r]]
    if pos: aucs.append(np.mean([(Z[r, p] > Z[r, neg]).mean() for p in pos]))
print(f"[signal] spotting AUC (in-phrase vs other covered words): mean {np.mean(aucs):.3f} over {len(aucs)} clips (0.5 = no signal)", flush=True)
# ---- T1 CV with spot bonus ----
Zs = [np.load(f) for f in sys.argv[2].split(",")]; WL = np.mean([z["t1_wl"] for z in Zs], 0); folds = Zs[0]["folds"]
D1 = np.load(os.path.join(os.environ["NSL_WORK"], "t1pool_D.npy")); UF = nsl.utility_matrix(bank); pos_ = {p: i for i, p in enumerate(bank)}
def run(lam):
    pred = np.empty(len(phr), object)
    for f in range(5):
        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
        B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
        dc = np.stack([D1[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
        s = WL[vi] @ B.T; s = s + 0.5 * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
        if lam:
            cov = [[widx[strip(w)] for w in W(p) if strip(w) in widx] for p in tb]
            bonus = np.stack([[Z[v, c].mean() if c else 0.0 for c in cov] for v in vi])
            s = s + lam * s.std(1, keepdims=True) * bonus
        P = nsl.softmax_np(s, 1.0); ix = [pos_[p] for p in tb]
        pred[vi] = [tb[c] for c in (P @ UF[np.ix_(ix, ix)].T).argmax(1)]
    return nsl.score_t1(list(pred), list(phr))
for lam in (0, 0.1, 0.25, 0.5, 1.0):
    print(f"[T1] spot lambda {lam}: {run(lam)}", flush=True)
