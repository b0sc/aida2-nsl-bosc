"""19 Dec: CV of inference-only T1 decoding variants (same harness as fixcv.py T1 block, base DTW / no trim).
usage: NSL_DATA=... NSL_WORK=... python t1_infer_cv.py PHASE [PHASE ...]   (aggregates only, NDA)
phases: base grid hub mbr len edit cons"""
import glob
import os
import sys
import time
import numpy as np
import dtw_t2
import nsl

SP = "/private/tmp/claude-501/s/806548064600/scratchpad"
metric = nsl.metric
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
del cache
phr = t1.phrase.values
Z1s = [np.load(f) for f in sorted(glob.glob("runs/kout/v3t1/work*/oof_*.npz"))]
assert all((z["folds"] == Z1s[0]["folds"]).all() for z in Z1s)
W = np.mean([z["t1_wl"] for z in Z1s], 0); folds = Z1s[0]["folds"]
D = np.load(f"{SP}/D_t1_base.npy")
pos = {p: i for i, p in enumerate(bank)}
vocab = sorted(vocab_index, key=vocab_index.get)
B01 = nsl.bank_word_matrix(bank, vocab_index)
nw = np.maximum(B01.sum(1), 1)
blen = np.array([len(metric._words(p)) for p in bank], float)

def sent_bleu_s(p, r):
    """smoothed sentence BLEU (as nsl.sent_bleu)."""
    return nsl.sent_bleu(p, r)

UTIL = {"mix": nsl.utility, "chrf": metric._chrf_plus_plus, "rouge": metric._rouge_l, "bleu": sent_bleu_s,
        "chrf_rouge": lambda p, r: 0.5 * metric._chrf_plus_plus(p, r) + 0.5 * metric._rouge_l(p, r)}
UM = {}
def umat(name):
    if name not in UM:
        f = f"{SP}/U_{name}.npy"
        if name == "mix":
            UM[name] = nsl.utility_matrix(bank)
        elif os.path.exists(f):
            UM[name] = np.load(f)
        else:
            fn = UTIL[name]
            U = np.array([[fn(a, b) for b in bank] for a in bank], np.float32)
            np.save(f, U); UM[name] = U
    return UM[name]

FOLD = []
for f in range(5):
    vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
    tb = sorted(set(phr[ti])); ix = np.array([pos[p] for p in tb])
    dc = np.stack([D[np.ix_(vi, ti[phr[ti] == p])].min(1) for p in tb], 1)
    FOLD.append((vi, ti, tb, ix, dc))

def scores(f, tau=1.0, gamma=1.0, lam=0.5, csls=0.0, lenb=0.0, lenmode="abs"):
    vi, ti, tb, ix, dc = FOLD[f]
    B = B01[ix] / nw[ix, None] ** gamma
    s = W[vi] @ B.T / tau
    if csls:  # subtract each phrase's mean score over the training-fold clips (OOF logits)
        s = s - csls * (W[ti] @ B.T / tau).mean(0, keepdims=True)
    if lenb:  # length prior: expected word count from sigmoid word probabilities
        L = (1 / (1 + np.exp(-W[vi]))).sum(1, keepdims=True)
        dl = np.abs(blen[ix][None] - L) if lenmode == "abs" else np.abs(np.log(blen[ix][None] / np.maximum(L, 1)))
        s = s - lenb * s.std(1, keepdims=True) * dl / (dl.std(1, keepdims=True) + 1e-6)
    s = s + lam * s.std(1, keepdims=True) * dtw_t2.zrow(-dc)
    return s

def decode(tau=1.0, gamma=1.0, lam=0.5, csls=0.0, lenb=0.0, lenmode="abs", T=1.0, util="mix", topk=0,
           hub=0.0, hubmode="col", argmax=False, ret_P=False):
    pred = np.empty(len(t1), object); Ps = {}
    for f in range(5):
        vi, ti, tb, ix, dc = FOLD[f]
        s = scores(f, tau, gamma, lam, csls, lenb, lenmode)
        P = nsl.softmax_np(s, T)
        if hub:
            if hubmode == "col":  # column-normalise over the fold's queries, then renormalise rows
                P = P / P.sum(0, keepdims=True) ** hub
            else:  # inverted softmax: softmax over queries per phrase, mixed with row softmax
                Q = nsl.softmax_np((s / T).T, 1.0).T
                P = P ** (1 - hub) * Q ** hub
            P = P / P.sum(1, keepdims=True)
        if topk:
            thr = -np.sort(-P, 1)[:, topk - 1:topk]
            P = np.where(P >= thr, P, 0); P = P / P.sum(1, keepdims=True)
        U = umat(util)[np.ix_(ix, ix)]
        c = P.argmax(1) if argmax else (P @ U.T).argmax(1)
        if topk:  # MBR restricted to top-K hypotheses too
            E = P @ U.T; E[P == 0] = -1; c = E.argmax(1)
        pred[vi] = [tb[k] for k in c]; Ps[f] = P
    sc = nsl.score_t1(list(pred), list(phr))
    return (sc, pred, Ps) if ret_P else sc

def show(name, sc, base):
    print(f"{name:44s} T1 {sc['t1']:.4f}  d {sc['t1'] - base:+.4f}  (B {sc['t1_bleu4']:.3f} R {sc['t1_rouge_l']:.3f} C {sc['t1_chrf++']:.3f})", flush=True)

base = decode()["t1"]
show("baseline (tau1 g1 lam.5 mix)", decode(), base)
phases = sys.argv[1:] or ["base"]

if "grid" in phases:
    for tau in (0.5, 1, 2):
        for g in (0.5, 1, 1.5):
            for lam in (0.25, 0.5, 0.75):
                show(f"tau{tau} gamma{g} lam{lam}", decode(tau=tau, gamma=g, lam=lam), base)
    show("argmax (no MBR)", decode(argmax=True), base)

if "hub" in phases:
    for h in (0.25, 0.5, 0.75, 1.0):
        show(f"hub col-norm alpha{h}", decode(hub=h), base)
    for h in (0.25, 0.5, 0.75):
        show(f"hub inverted-softmax mix{h}", decode(hub=h, hubmode="inv"), base)
    for c in (0.25, 0.5, 1.0):
        show(f"CSLS train-mean w{c}", decode(csls=c), base)

if "mbr" in phases:
    for u in ("chrf", "rouge", "bleu", "chrf_rouge"):
        show(f"MBR util={u}", decode(util=u), base)
    for k in (5, 10, 20, 50):
        show(f"MBR top-K {k}", decode(topk=k), base)
    for T in (0.5, 2):
        show(f"P temperature {T}", decode(T=T), base)
    for T in (0.25, 4):
        show(f"P temperature {T}", decode(T=T), base)

if "len" in phases:
    for lm in ("abs", "log"):
        for b in (0.1, 0.25, 0.5):
            show(f"length prior {lm} b{b}", decode(lenb=b, lenmode=lm), base)

if "edit" in phases or "cons" in phases:
    # hill-climb over strings: maximise E[U(x, c')] under P restricted to top-K bank phrases
    KE, M = int(os.environ.get("KE", 20)), int(os.environ.get("MW", 6))
    util = os.environ.get("EU", "mix"); fn = UTIL[util]
    sc0, pred0, Ps = decode(util=util, ret_P=True)
    def eu(x, refs, w):
        return sum(wi * fn(x, r) for r, wi in zip(refs, w))
    for mode in [m for m in ("edit", "cons") if m in phases]:
        t0 = time.time(); pred = pred0.copy(); nchg = 0
        for f in range(5):
            vi, ti, tb, ix, dc = FOLD[f]; P = Ps[f]
            for qi, q in enumerate(vi):
                top = np.argsort(-P[qi])[:KE]; refs = [tb[k] for k in top]; w = P[qi, top] / P[qi, top].sum()
                cur = metric._words(pred0[q]); best = eu(" ".join(cur), refs, w)
                if mode == "edit":
                    cand_w = [vocab[j] for j in np.argsort(-W[q])[:M * 3]]
                else:  # consensus: words of the top-5 phrases weighted by P
                    cand_w = list(dict.fromkeys(w_ for r in refs[:5] for w_ in metric._words(r)))
                for _ in range(4):
                    moves = [cur[:i] + cur[i + 1:] for i in range(len(cur)) if len(cur) > 1]
                    add = [x for x in cand_w if x not in cur][:M]
                    moves += [cur[:i] + [x] + cur[i:] for x in add for i in range(len(cur) + 1)]
                    moves += [cur[:i] + [x] + cur[i + 1:] for x in add for i in range(len(cur))]
                    vals = [eu(" ".join(m), refs, w) for m in moves]
                    if not vals or max(vals) <= best + 1e-9:
                        break
                    best = max(vals); cur = moves[int(np.argmax(vals))]
                new = " ".join(cur); nchg += new != pred0[q]; pred[q] = new
            print(f"  {mode} fold {f} done {time.time() - t0:.0f}s", flush=True)
        show(f"{mode} hill-climb K{KE} M{M} util {util} ({nchg} changed)", nsl.score_t1(list(pred), list(phr)), base)

if "slen" in phases:  # signed length bias (corpus BLEU brevity penalty) + aggregate length ratio
    sc, pred, _ = decode(ret_P=True)
    pl = sum(len(metric._words(p)) for p in pred); rl = sum(len(metric._words(p)) for p in phr)
    print(f"baseline pred/ref word-length ratio {pl / rl:.3f}", flush=True)
    for b in (-0.2, -0.1, 0.1, 0.2, 0.3):
        pred = np.empty(len(t1), object)
        for f in range(5):
            vi, ti, tb, ix, dc = FOLD[f]
            s = scores(f); s = s + b * s.std(1, keepdims=True) * (blen[ix] - blen[ix].mean()) / blen[ix].std()
            P = nsl.softmax_np(s); U = umat("mix")[np.ix_(ix, ix)]
            pred[vi] = [tb[k] for k in (P @ U.T).argmax(1)]
        pl = sum(len(metric._words(p)) for p in pred)
        show(f"signed length bias b{b} (ratio {pl / rl:.2f})", nsl.score_t1(list(pred), list(phr)), base)
    for u in ("chrf_rouge",):
        for k in (15, 20, 30):
            for h in (0.0, 0.5):
                show(f"combo util {u} topK {k} hub {h}", decode(util=u, topk=k, hub=h), base)
