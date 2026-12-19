"""19 Dec: label-free DTW check of deyaw_repair on TEST T2 (aggregates only, NDA): mean nearest-gallery DTW distance (lower = test clips
look more like training clips) for raw / de-yaw / wrong-way control, all after the shoulder repair (DTW features are translation-free)."""
import os, numpy as np, nsl, dtw_t2
t1, t2, test, sign_list, sign_index, vocab_index, bank, raw = nsl.setup()
te2 = [int(s) for s in test.sequence_id[test.task_type == "recognition"]]; gal = [int(s) for s in t2.sequence_id]
glab = np.array([sign_index[s] for s in t2.sign])
V = {"raw": raw}
for fr in ("1", "0.5", "-1"):
    os.environ["NSL_DEYAW_FRAC"] = fr; V[f"deyaw {fr}"] = nsl.deyaw_repair(raw, t1, t2, test)
tops = {}
for name, c in V.items():
    q = {s: nsl.trim_idle(*c[s]) for s in te2} | {s: nsl.trim_idle(*raw[s]) for s in gal}
    for pw in (2.0, 0.0):
        d = dtw_t2.dtw_distances(q, te2, gal, palm=pw, elbow=False, spread=True); srt = np.sort(d, 1)
        tops[(name, pw)] = glab[d.argmin(1)]
        print(f"[{name:9s} palm {pw}] mean nearest DTW {srt[:, 0].mean():.4f} | mean 5-nearest {srt[:, :5].mean():.4f} | margin top2-top1 {np.mean(srt[:, 1] - srt[:, 0]):.4f}", flush=True)
print("DTW top-1 changed vs raw (palm 2):", {k[0]: int(np.sum(v != tops[('raw', 2.0)])) for k, v in tops.items() if k[1] == 2.0})
