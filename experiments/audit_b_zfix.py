# audit B: proposed z-convention fix for TEST clips. Train: hand wrist z == 0 exactly and face z centred per frame;
# test: neither. zfix_load_seq = nsl.load_seq after putting test raw z into the training convention.
# Self-check: training clips are unchanged (max abs diff), test z inputs move to the training ranges (aggregate only).
import os, numpy as np, pandas as pd, nsl
def zfix_load_seq(path):
    orig = np.load
    def patched(p, **kw):
        a = dict(orig(p, **kw))
        for k in ("left_hand", "right_hand"):
            h = a[k].copy(); pres = np.abs(h).sum((1, 2)) > 0
            h[pres, :, 2] -= h[pres, :1, 2]; a[k] = h  # hand z relative to its wrist, as in training
        f = a["face"].copy(); pres = np.abs(f).sum((1, 2)) > 0
        f[pres, :, 2] -= f[pres, :, 2].mean(1, keepdims=True); a["face"] = f  # face z centred per frame, as in training
        return _Ctx(a)
    nsl.np.load = patched
    try: return nsl.load_seq(path)
    finally: nsl.np.load = orig
class _Ctx(dict):
    def __enter__(self): return self
    def __exit__(self, *a): return False
if __name__ == "__main__":
    t1, t2, te, _ = nsl.load_tables()
    tr = t2.sample(40, random_state=0).path
    d = [np.abs(zfix_load_seq(p)[0].astype(np.float32) - nsl.load_seq(p)[0].astype(np.float32)).max() for p in tr]
    print("train max |change| (cache units): median %.4f max %.4f" % (np.median(d), np.max(d)))
    P = sorted(set(t2.participant_id) | set(te.participant_id)); IX = {q: i for i, q in enumerate(P)}
    for nm, fn in (("before", nsl.load_seq), ("after", zfix_load_seq)):
        st = {}
        for p, pid in zip(te.path, te.participant_id):
            x, m = fn(p); x = x.astype(np.float32); hm = m[:, 28] & m[:, 49]
            if hm.sum() < 3: continue
            both = hm[1:] & hm[:-1]
            st.setdefault(IX[pid], []).append((np.median(x[hm, 28, 2] - x[hm, 49:, 2].mean(1)), np.median(np.abs(np.diff(x[:, 28, 2]))[both])))
        print(nm, {k: tuple(np.round(np.median(v, 0), 3)) for k, v in sorted(st.items()) if len(v) >= 3}, "(signer: rh wrist z - face z, |rh wrist z vel|)")
