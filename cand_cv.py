"""19 Dec (Mac): local CV score of each final candidate's test-time pipeline under ALL measured test effects at once (aggregates only, NDA).
Hold-out queries go through: camera yaw 20-37 deg (nsl.yaw_view) -> shoulder misplacement 0.41 sw (hands+face moved) -> landmark jitter
(smooth_cv levels) -> v3 pose corruption (nsl.pose_corrupt). Each candidate then applies its repairs in nsl.setup order
(smooth -> de-yaw -> shoulder repair) before the DTW. Embeddings/word posteriors come from the v3 CV dumps (model side is not re-run).
usage: NSL_DATA=... NSL_WORK=... python cand_cv.py T2DUMPS(+) T1DUMPS(+)"""
import os
import sys
import numpy as np
import pandas as pd

t2d, t1d = sys.argv[1].split("+"), sys.argv[2].split("+")
sys.argv = [sys.argv[0], t2d[0], t2d[0]]
exec(open("fixcv.py").read().split("# ---- T2")[0])
Z2 = [dict(np.load(p)) for p in t2d]
SD = np.zeros(77, np.float32); SD[7:49] = 0.04; SD[49:77] = 0.012; SD[1:3] = 0.02
pid2 = t2.participant_id.values
os.environ["NSL_SHREPAIR_TASK"] = "both"; os.environ["NSL_DEYAW_TASK"] = "both"


def simulate(sids, rng):
    out = {}
    for s in sids:
        x, m = cache[s]
        x = nsl.yaw_view(x, m, rng.choice([-1, 1]) * rng.uniform(20, 37)).astype(np.float32)
        a = rng.uniform(0, 2 * np.pi); x = x.copy(); x[:, 7:, :2] += 0.41 * np.array([np.cos(a), np.sin(a)], np.float32)
        x = x + rng.normal(0, 1, x.shape).astype(np.float32) * SD[None, :, None]; x[~m] = 0
        x, m2 = nsl.pose_corrupt(x.astype(np.float16), m, rng)
        out[s] = (x.astype(np.float16), m2)
    return out


def repair(c, sids, pids, task, steps):
    fake = pd.DataFrame({"sequence_id": sids, "participant_id": pids, "task_type": task, "path": ""})
    c = dict(c)
    if "smooth" in steps:
        for s in sids:
            x, m = c[s]; c[s] = (nsl.smooth_clip(x, m, 1.0).astype(np.float16), m)
    if "deyaw" in steps:
        c = nsl.deyaw_repair(c, t1, t2, fake)
    if "shrepair" in steps:
        c = nsl.shoulder_repair(c, t1, t2, fake)
    return c


PIPE2 = [("clean queries (no test effects), 4 dumps", None, (), 4),
         ("X15-like: no repairs, 2 dumps", "sim", (), 2),
         ("X20: shoulder repair, 2 dumps", "sim", ("shrepair",), 2),
         ("X21/X21t: shoulder repair, 4 dumps", "sim", ("shrepair",), 4),
         ("X22: + DTW de-yaw", "sim", ("deyaw", "shrepair"), 4),
         ("X23: + smoothing 1", "sim", ("smooth", "deyaw", "shrepair"), 4),
         ("smoothing only + shoulder repair (no de-yaw)", "sim", ("smooth", "shrepair"), 4)]
res = {}
for f in range(5):
    frng = np.random.default_rng(0 * 100 + f)
    va = np.array(sorted({int(frng.choice(ix)) for ix in repeated})); tr = np.setdiff1d(np.arange(len(t2)), va)
    sim = simulate(sid[va], np.random.default_rng(777 + f))
    truth = list(t2.sign.values[va])
    for name, q, steps, nd in PIPE2:
        c = dict(cache) if q is None else repair(cache | sim, sid[va], pid2[va], "recognition", steps)
        qq = {s: nsl.trim_idle(*c[s]) for s in sid[va]} | {s: nsl.trim_idle(*cache[s]) for s in sid[tr]}
        d = dtw_t2.dtw_distances(qq, sid[va], sid[tr], palm=2.0, elbow=False, spread=True)
        S = np.mean([dtw_t2.fused_class_scores(z[f"va_em{f}"], z[f"tr_em{f}"], y[tr], len(sign_list), d, 1.5) for z in Z2[:nd]], 0)
        res.setdefault(("T2", name), []).append(nsl.score_t2([sign_list[i] for i in S.argmax(1)], truth)["t2"])
    print(f"T2 fold {f} done", flush=True)

phr, sids1, pid1 = t1.phrase.values, t1.sequence_id.astype(int).values, t1.participant_id.values
Z1 = [np.load(p) for p in t1d]; WL = np.mean([z["t1_wl"] for z in Z1], 0); folds = Z1[0]["folds"]
UF = nsl.utility_matrix(bank); pos_ = {p: i for i, p in enumerate(bank)}
sim1 = simulate(sids1, np.random.default_rng(31337))
PIPE1 = [("clean queries", None, ()), ("X20/X21t: no T1 repair", "sim", ()), ("X23: smoothing 1", "sim", ("smooth",)),
         ("X24b: smoothing + de-yaw", "sim", ("smooth", "deyaw")), ("de-yaw only", "sim", ("deyaw",))]
for name, q, steps in PIPE1:
    c = dict(cache) if q is None else repair(cache | sim1, sids1, pid1, "translation", steps)
    pred = np.empty(len(phr), object)
    for f in range(5):
        vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]; tb = sorted(set(phr[ti]))
        qq = {sids1[i]: nsl.trim_hand(*c[sids1[i]]) for i in vi} | {sids1[i]: nsl.trim_hand(*cache[sids1[i]]) for i in ti}
        D = dtw_t2.dtw_distances(qq, list(sids1[vi]), list(sids1[ti]))
        B = nsl.bank_word_matrix(tb, vocab_index); B = B / np.maximum(B.sum(1, keepdims=True), 1)
        dc = np.stack([D[:, phr[ti] == p].min(1) for p in tb], 1)
        s_ = WL[vi] @ B.T; s_ = s_ + 0.5 * s_.std(1, keepdims=True) * dtw_t2.zrow(-dc)
        P = nsl.softmax_np(s_, 1.0); ix = [pos_[p] for p in tb]
        pred[vi] = [tb[k] for k in (P @ UF[np.ix_(ix, ix)].T).argmax(1)]
    res[("T1", name)] = [nsl.score_t1(list(pred), list(phr))["t1"]]
    print(f"T1 {name} done", flush=True)
for k, v in res.items():
    print(f"[{k[0]}] {k[1]:46s}: {np.mean(v):.4f}  folds {[round(x, 3) for x in v]}")
