"""19 Dec: mine extra T2 gallery clips from T1 sentence clips (data-level idea).
For each T1 clip and each phrase word that is a T2 sign label, find the window of the sentence clip that best matches
that sign's T2 training clip(s) by angle-feature DTW (same features as the X15 T2 DTW: palm 2, no elbow, spread).
Writes runs/mined_t1.json = [[t1_sid, start, end, sign, dist], ...] and prints AGGREGATES only (NDA)."""
import collections
import json

import numpy as np

import dtw_t2
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
KW = dict(palm=True, elbow=False, spread=True)
cols = dtw_t2.palm_columns(False, True)


def feats(xyz, m, L=32):
    return dtw_t2.angle_feats(xyz, m, L=L, **KW)


refs = collections.defaultdict(list)
for r in t2.itertuples():
    refs[r.sign].append(nsl.trim_idle(*cache[int(r.sequence_id)]))
G = np.stack([feats(*x) for v in refs.values() for x in v])
sd = G.std((0, 1)) + 1e-6


def norm(f):
    f = f / sd
    f[..., cols] *= 2.0
    return f


rng = np.random.default_rng(0)
Gn = norm(G.copy())
idx = rng.choice(len(Gn), 300, replace=False)
nn = [np.sort(dtw_t2.dtw_many(Gn[i], Gn[np.setdiff1d(idx, [i])]))[0] for i in idx[:120]]
print("T2 clip-to-clip nearest DTW (of 300 random): median %.3f p25 %.3f" % (np.median(nn), np.percentile(nn, 25)), flush=True)
signs = set(refs)
out = []
for r in t1.itertuples():
    sid = int(r.sequence_id)
    xyz, m = cache[sid]
    T = len(m)
    for w in [w for w in dict.fromkeys(str(r.phrase).split()) if w in signs]:
        best = (np.inf, 0, 0)
        for rx, rm in refs[w]:
            q = norm(feats(rx, rm))
            n = len(rm)
            wins = [(s, s + L) for L in sorted({max(8, int(n * f)) for f in (0.4, 0.55, 0.7, 0.85, 1.0, 1.2)}) if L <= T
                    for s in range(0, T - L + 1, 3)]
            if not wins:
                continue
            W = np.stack([norm(feats(xyz[s:e], m[s:e])) for s, e in wins])
            d = dtw_t2.dtw_many(q, W)
            k = int(d.argmin())
            if d[k] < best[0]:
                best = (float(d[k]), *wins[k])
        if np.isfinite(best[0]):
            out.append([sid, int(best[1]), int(best[2]), w, best[0]])
d = np.array([o[4] for o in out])
print("pairs mined", len(out), "distinct signs", len({o[3] for o in out}),
      "dist median %.3f p25 %.3f p75 %.3f" % tuple(np.percentile(d, [50, 25, 75])), flush=True)
ctrl = []
for sid, s, e, w, _ in out[:300]:
    xyz, m = cache[sid]
    T, L = len(m), e - s
    s2 = int(rng.integers(0, T - L + 1))
    rx, rm = refs[w][0]
    ctrl.append(dtw_t2.dtw_many(norm(feats(rx, rm)), norm(feats(xyz[s2:s2 + L], m[s2:s2 + L]))[None])[0])
print("control random-window dist median %.3f" % np.median(ctrl))
json.dump(out, open("runs/mined_t1.json", "w"), ensure_ascii=False)
