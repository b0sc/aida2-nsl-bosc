"""Final: multi-dataset pretraining of the nsl.py encoder, for NSL recognition (T2) only.

Extends nsl/islr_pretrain_xs.py (ASL, asl-signs) with INCLUDE (Indian SL landmarks in the same parquet format), one
softmax per dataset over a shared encoder (as in Logos, arXiv 2505.10481), optional finger angles and encoder width.
Whole ASL signers are held out, so the reported cross-signer accuracy compares with the earlier runs (0.668, 0.705).
Usage: python pretrain_multi.py --root ASL_DIR --include INCLUDE_KEYPOINTS_DIR --epochs 40 --angles --out islr_xs.pt
Prints aggregates only (NDA).
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import nsl

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--max-clips", type=int, default=0, help="0 = all")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--val-signers", type=int, default=3)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--out", default="islr_xs.pt")
ap.add_argument("--include", required=True, help="INCLUDE keypoints folder: category/word/*.parquet")
ap.add_argument("--repeat", type=int, default=3, help="times each INCLUDE clip is seen per epoch")
ap.add_argument("--angles", action="store_true")
a = ap.parse_args()
nsl.ABL["strong_aug"] = True
nsl.ABL["angles"] = a.angles
nsl.DIN = nsl.NJ * 3 * 2 + 42 * 3 + 4 + (30 if a.angles else 0)
ROOT = nsl.Path(a.root)


def load_islr(path):
    df = pd.read_parquet(ROOT / path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(df.frame.unique())
    fi = {f: i for i, f in enumerate(frames)}
    T = len(frames)
    parts = {}
    for typ, n in (("pose", 33), ("left_hand", 21), ("right_hand", 21), ("face", 468)):
        arr = np.zeros((T, n, 3), np.float32)
        sub = df[(df.type == typ) & (df.landmark_index < n)]  # INCLUDE has 478 face points
        if len(sub):
            arr[sub.frame.map(fi).values, sub.landmark_index.values] = np.nan_to_num(sub[["x", "y", "z"]].values)
        parts[typ] = arr
    pose, lh, rh, face = parts["pose"], parts["left_hand"], parts["right_hand"], parts["face"]
    # identical to nsl.load_seq from here on
    pm, lm, rm, fm = [np.abs(x).sum((1, 2)) > 0 for x in (pose, lh, rh, face)]
    xyz = np.concatenate([pose[:, nsl.POSE], lh, rh, face[:, nsl.FACE]], 1).astype(np.float32)
    mask = np.zeros((T, nsl.NJ), bool)
    mask[:, :7] = pm[:, None]
    mask[:, nsl.LH] = lm[:, None]
    mask[:, nsl.RH] = rm[:, None]
    mask[:, 49:] = fm[:, None]
    if pm.any():
        sh = pose[pm][:, [11, 12]]
        center = np.median((sh[:, 0] + sh[:, 1]) / 2, 0)
        width = float(np.median(np.linalg.norm(sh[:, 0, :2] - sh[:, 1, :2], axis=-1)))
    else:
        center, width = np.zeros(3, np.float32), 0.3
    xyz = (xyz - center) / max(width, 1e-3)
    xyz[~mask] = 0
    return np.clip(xyz, -10, 10).astype(np.float16), mask


def part_stats(seqs):
    """Aggregate per-part mean/std of normalised coordinates over detected joints, and wrist-below-shoulder rate."""
    out = {}
    for name, sl in (("pose", slice(0, 7)), ("lhand", nsl.LH), ("rhand", nsl.RH), ("face", slice(49, nsl.NJ))):
        v = np.concatenate([x[:, sl][m[:, sl]].astype(np.float32) for x, m in seqs if m[:, sl].any()] or [np.zeros((1, 3))])
        out[name] = {"n": int(len(v)), "mean": np.round(v.mean(0), 3).tolist(), "std": np.round(v.std(0), 3).tolist()}
    # POSE = [0 nose, 11, 12 shoulders, 13, 14 elbows, 15, 16 wrists]; y grows downwards in MediaPipe image coords
    below = [float(np.mean(x[m[:, 5], 5, 1] > x[m[:, 5], 1, 1])) for x, m in seqs if m[:, 5].any()]
    nose_up = [float(np.mean(x[m[:, 0], 0, 1] < 0)) for x, m in seqs if m[:, 0].any()]
    out["wrist_below_shoulder"] = round(float(np.mean(below)), 3) if below else None
    out["nose_above_shoulder_centre"] = round(float(np.mean(nose_up)), 3) if nose_up else None
    return out


if __name__ == "__main__":
    t0 = time.time()
    meta = pd.read_csv(ROOT / "train.csv")
    if a.max_clips:
        meta = meta.iloc[np.random.default_rng(0).permutation(len(meta))[:a.max_clips]].reset_index(drop=True)
    classes = sorted(meta.sign.unique())
    cidx = {s: i for i, s in enumerate(classes)}
    if a.workers:
        with mp.get_context("fork").Pool(a.workers) as pool:
            data = pool.map(load_islr, list(meta.path), chunksize=64)
    else:
        data = [load_islr(p) for p in meta.path]
    ys = meta.sign.map(cidx).values
    pids = meta.participant_id.values
    n_asl, n_cls = len(data), len(classes)
    inc = sorted(nsl.Path(a.include).glob("*/*/*.parquet"))
    words = sorted({p.parent.relative_to(a.include).as_posix() for p in inc})
    windex = {w: i for i, w in enumerate(words)}
    with mp.get_context("fork").Pool(a.workers) as pool:
        data += [nsl.trim_idle(x.astype(np.float32), m) for x, m in pool.map(load_islr, inc, chunksize=32)]  # ROOT / absolute path = the path
    ys = np.concatenate([ys, [n_cls + windex[p.parent.relative_to(a.include).as_posix()] for p in inc]])
    print(f"INCLUDE clips {len(inc)}, classes {len(words)}", flush=True)
    print(f"ISLR clips {len(data)}, classes {len(classes)}, signers {len(set(pids))}, "
          f"median frames {np.median([len(d[0]) for d in data]):.0f}, loaded in {time.time() - t0:.0f}s", flush=True)

    # coordinate-convention check (aggregates only): ISLR vs a sample of NSL T2 clips through nsl.load_seq
    t1, t2, test, *_ = nsl.load_tables()
    samp = t2.path.sample(min(300, len(t2)), random_state=0) if "path" in t2 else []
    nsl_seqs = [nsl.load_seq(p) for p in samp]
    rng = np.random.default_rng(0)
    islr_s = [data[i] for i in rng.choice(n_asl, 300, replace=False)]
    check = {"islr": part_stats(islr_s), "include": part_stats(data[n_asl:][::15]), "nsl": part_stats(nsl_seqs) if nsl_seqs else "no path column"}
    print("COORD_CHECK", json.dumps(check), flush=True)

    # signer-disjoint split
    up = np.unique(pids)
    val_p = set(rng.choice(up, a.val_signers, replace=False).tolist())
    xs_ids = [i for i in range(n_asl) if pids[i] in val_p]
    seen = [i for i in range(n_asl) if pids[i] not in val_p]
    seen_val = set(rng.choice(seen, min(2000, len(seen) // 10), replace=False).tolist())
    inc_ids = list(range(n_asl, len(data)))
    inc_val = set(rng.choice(inc_ids, len(inc_ids) // 10, replace=False).tolist())
    tr_ids = [i for i in seen if i not in seen_val] + [i for i in inc_ids if i not in inc_val] * a.repeat
    print(f"split: train {len(tr_ids)} clips / {len(up) - len(val_p)} signers; seen-signer val {len(seen_val)}; "
          f"held-out signers {len(val_p)} with {len(xs_ids)} clips", flush=True)

    class DS(torch.utils.data.Dataset):
        def __init__(self, ids):
            self.ids = ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, k):
            i = self.ids[k]
            xyz, m = nsl.augment(*data[i], np.random.default_rng())
            xyz, m = nsl.resample(xyz, m, nsl.L_T2)
            return torch.from_numpy(nsl.feats(xyz, m)), int(ys[i])

    def evaluate(model, ids):
        model.eval()
        ids = sorted(ids)
        correct = 0
        with torch.no_grad():
            for k in range(0, len(ids), 512):
                b = ids[k:k + 512]
                xb = torch.stack([torch.from_numpy(nsl.feats(*nsl.resample(data[i][0].astype(np.float32), data[i][1], nsl.L_T2)))
                                  for i in b]).to(nsl.DEV)
                lg, off = model(xb)[0], n_cls if b[0] >= n_asl else 0
                lg = lg[:, n_cls:] if off else lg[:, :n_cls]
                correct += int((lg.argmax(1).cpu().numpy() + off == ys[b]).sum())
        return correct / max(len(ids), 1)

    dl = torch.utils.data.DataLoader(DS(tr_ids), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0, multiprocessing_context="fork" if a.workers else None)
    torch.manual_seed(0)
    model = nsl.Net(n_cls + len(words), 1).to(nsl.DEV)
    core = model
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:  # Kaggle T4 x2: split each batch across both GPUs
        model = torch.nn.DataParallel(model)
        print(f"DataParallel over {torch.cuda.device_count()} GPUs", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=len(dl) * a.epochs, pct_start=0.1)
    hist = []
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            ls, _ = model(x.to(nsl.DEV))
            y = y.to(nsl.DEV)
            isl = y >= n_cls  # separate softmax per language
            loss = (F.cross_entropy(ls[~isl, :n_cls], y[~isl], label_smoothing=0.1, reduction="sum")
                    + F.cross_entropy(ls[isl, n_cls:], y[isl] - n_cls, label_smoothing=0.1, reduction="sum")) / len(y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        if (ep + 1) % 3 == 0 or ep + 1 == a.epochs:
            seen_acc, xs_acc = evaluate(model, seen_val), evaluate(model, xs_ids)
            hist.append({"epoch": ep + 1, "loss": round(tot / n, 4), "seen_signer_acc": round(seen_acc, 4),
                         "cross_signer_acc": round(xs_acc, 4), "include_acc": round(evaluate(model, inc_val), 4)})
            torch.save({k: v for k, v in core.state_dict().items() if not k.startswith(("sign.", "word.", "spk."))}, a.out)
            print(f"  epoch {ep + 1}/{a.epochs} loss {tot / n:.3f} ISLR seen-signer acc {seen_acc:.3f} "
                  f"cross-signer acc {xs_acc:.3f} INCLUDE acc {hist[-1]['include_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    enc = {k: v for k, v in core.state_dict().items() if not k.startswith(("sign.", "word.", "spk."))}
    torch.save(enc, a.out)
    json.dump({"history": hist, "n_tensors": len(enc), "classes": len(classes), "val_signers": len(val_p),
               "minutes": round((time.time() - t0) / 60, 1)}, open(str(a.out) + ".json", "w"))
    print(f"wrote {a.out}: {len(enc)} encoder tensors; total {(time.time() - t0) / 60:.1f} min")
