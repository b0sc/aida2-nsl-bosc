"""19 Dec (Mac) data-cleanliness gaps (aggregates only, NDA): label normalisation collisions, duplicate clips, test<->train
copies, residual head roll (eye line), hand flicker gaps."""
import hashlib, unicodedata, re, collections
import numpy as np
import nsl
t1, t2, test, sign_list, sign_index, vocab_index, bank, cache = nsl.setup()
norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()
for name, col in (("T2 labels", t2.sign), ("T1 phrases", t1.phrase)):
    u = col.unique(); g = collections.defaultdict(set)
    for s in u: g[norm(s)].add(s)
    g2 = collections.defaultdict(set)
    for s in u: g2[re.sub(r"[\s\u200c\u200d।.,?!'\"()-]", "", norm(s))].add(s)
    print(f"{name}: {len(u)} unique, NFC/space collisions {sum(len(v) > 1 for v in g.values())}, punct/ZWJ-stripped collisions {sum(len(v) > 1 for v in g2.values())}")
# T2 label strings that are not in the official label map or vice versa
print(f"T2 labels in sign_list: {np.mean([s in sign_index for s in t2.sign.unique()]):.3f}; sign_list size {len(sign_list)}")
# T1 phrases that equal a T2 label (single-sign sentences)
print(f"T1 phrases equal to a T2 label: {np.mean([norm(p) in set(map(norm, t2.sign)) for p in t1.phrase]):.3f}")
# duplicate clips by content hash
def h(s):
    x, m = cache[int(s)]; return hashlib.md5(np.ascontiguousarray(x).tobytes() + m.tobytes()).hexdigest()
H = {int(s): h(s) for df in (t1, t2, test) for s in df.sequence_id}
tr_ids = [int(s) for s in t2.sequence_id]; c = collections.Counter(H[s] for s in tr_ids)
dup = [k for k, v in c.items() if v > 1]
lab = dict(zip(t2.sequence_id.astype(int), t2.sign))
conf = sum(len({lab[s] for s in tr_ids if H[s] == k}) > 1 for k in dup)
print(f"T2 train exact-duplicate clip groups {len(dup)}, with conflicting labels {conf}")
allt = set(H[int(s)] for s in list(t1.sequence_id) + list(t2.sequence_id))
print(f"test clips byte-identical to a training clip: {sum(H[int(s)] in allt for s in test.sequence_id)}/{len(test)}")
# near-copies: length + first-frame hand coordinates rounded
def sig(s):
    x, m = cache[int(s)]; x = x.astype(np.float32)
    return (len(x), tuple(np.round(x[len(x)//2, 7:49].ravel(), 1)))
S = collections.Counter(sig(s) for s in tr_ids)
print(f"test T2 clips with a training clip of identical length+mid-frame hand shape (0.1 sw): {sum(sig(s) in S for s in test.sequence_id[test.task_type=='recognition'])}")
# T1/T2 duplicates inside training (same clip used for both tasks)
t1h = set(H[int(s)] for s in t1.sequence_id)
print(f"T2 train clips identical to a T1 train clip: {sum(H[s] in t1h for s in tr_ids)}")
# residual roll from the face (eye corners approximated by face-point PCA 2D major axis)
def froll(x, m):
    fm = m[:, 49:77].all(1)
    if fm.sum() < 3: return None
    F = x[fm][:, 49:77, :2].astype(np.float64); a = []
    for f in F[::max(1, len(F)//10)]:
        v = np.linalg.svd(f - f.mean(0))[2][0]; v = v if v[0] > 0 else -v; a.append(np.degrees(np.arctan2(v[1], v[0])))
    return float(np.median(a))
import pandas as pd
rows = []
for df, split in ((t1, "train"), (t2, "train"), (test, "test")):
    for s, p in zip(df.sequence_id, df.participant_id):
        r = froll(*cache[int(s)]);
        if r is not None: rows.append((split, p, r))
R = pd.DataFrame(rows, columns=["split", "pid", "roll"])
g = R.groupby(["pid", "split"]).roll.median().unstack()
g = g.dropna()
print("face-axis roll test-minus-train per test signer (deg):", [round(v, 1) for v in (g.test - g.train).values])
# hand flicker: short gaps (<=3 frames) in hand presence per 100 frames
def gaps(m, part):
    p = m[:, part].any(1).astype(int); d = np.diff(np.r_[0, p, 0]); st, en = np.where(d == -1)[0], np.where(d == 1)[0]
    # gaps between runs
    on, off = np.where(d == 1)[0], np.where(d == -1)[0]
    g = on[1:] - off[:-1]
    return (g <= 3).sum() * 100 / max(len(p), 1)
for split, df in (("train T2", t2), ("test", test)):
    print(f"{split}: short hand gaps (<=3 fr) per 100 frames: RH {np.mean([gaps(cache[int(s)][1], nsl.RH) for s in df.sequence_id]):.2f} LH {np.mean([gaps(cache[int(s)][1], nsl.LH) for s in df.sequence_id]):.2f}")
