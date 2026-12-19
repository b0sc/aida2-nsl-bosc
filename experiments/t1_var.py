"""17 Dec: T1 CV score of the corrupted-query variants dumped by `NSL_SHIFT3=1 nsl.py cv --dump` (MBR, gamma 1, tau 1, no DTW).
usage: python t1_var.py dump.npz ...   Aggregates only (NDA)."""
import sys
import numpy as np
import nsl

t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
U = nsl.utility_matrix(bank)
pos = {p: i for i, p in enumerate(bank)}
phr = t1.phrase.values
for path in sys.argv[1:]:
    Z = np.load(path)
    folds = Z["folds"]
    line = path.split("/")[-2][:28]
    for key in ("t1_wl", "t1_wl_raw", "t1_wl_P1", "t1_wl_P2"):
        if key not in Z.files:
            continue
        pred = np.empty(len(t1), object)
        for f in range(5):
            vi, ti = np.where(folds == f)[0], np.where(folds != f)[0]
            tb = sorted(set(phr[ti]))
            B = nsl.bank_word_matrix(tb, vocab_index)
            B = B / np.maximum(B.sum(1, keepdims=True), 1)
            s = Z[key][vi] @ B.T
            ix = [pos[p] for p in tb]
            pred[vi] = [tb[c] for c in (nsl.softmax_np(s) @ U[np.ix_(ix, ix)].T).argmax(1)]
        line += f" | {key.replace('t1_wl', 'clean') if key == 't1_wl' else key[6:]} {nsl.score_t1(list(pred), list(phr))['t1']:.4f}"
    print(line, flush=True)
