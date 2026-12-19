"""Label-free check of test-time corrections: are test embeddings closer to the training manifold after the fix?

usage: NSL_DATA=... NSL_WORK=<dir with model_seed*.pt> python proxy_shift.py --arch convtf [--seeds 3]
For each variant (none / canon / canon+align) prints, per task, the median nearest-neighbour cosine of test clips to
training clips of the same task (centred embeddings), next to the in-distribution reference (training clips of the
same signers, leave-one-out). Aggregate numbers only (NDA).
"""
import argparse
import sys

import numpy as np
import torch

sys.argv, _argv = sys.argv[:1], sys.argv[1:]
import nsl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="convtf")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args(_argv)
nsl.CFG["arch"] = a.arch
nsl.ABL["angles"] = True
nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + 30
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
models = []
for s in range(a.seeds):
    m = nsl.Net(len(sign_list), len(vocab_index)).to(nsl.DEV)
    m.load_state_dict(torch.load(nsl.WORK / f"model_seed{s}.pt", map_location=nsl.DEV))
    models.append(m.eval())


def emb(c, sids, L):
    return np.mean([nsl.predict(m, c, [int(x) for x in sids], L)[2] for m in models], 0)


def nn_cos(q, g, loo=False):
    mu = g.mean(0, keepdims=True)
    q, g = q - mu, g - mu
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    S = q @ g.T
    if loo:
        np.fill_diagonal(S, -1)
    return float(np.median(S.max(1)))


variants = {"none": cache}
variants["canon"] = nsl.test_canon(cache, t1, t2, test)
nsl.CFG["test_align"] = True
variants["canon+align"] = nsl.test_canon(cache, t1, t2, test)
for task, tr, L in (("recognition", t2, nsl.L_T2), ("translation", t1, nsl.L_T1)):
    te = test[test.task_type == task]
    g = emb(cache, tr.sequence_id, L)
    same = tr.participant_id.isin(set(te.participant_id)).values
    gs = g.copy(); mu = g.mean(0, keepdims=True); gs = gs - mu; gs /= np.linalg.norm(gs, axis=1, keepdims=True)
    S = gs[same] @ gs.T
    S[np.arange(same.sum()), np.where(same)[0]] = -1  # exclude each clip itself
    ref = float(np.median(S.max(1)))
    line = f"{task[:5]}: train-ref(LOO) {ref:.3f}"
    for name, c in variants.items():
        line += f" | {name} {nn_cos(emb(c, te.sequence_id, L), g):.3f}"
    print(line, flush=True)
