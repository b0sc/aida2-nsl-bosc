"""19 Dec: which landmark set is horizontally squashed in test? Anatomical aspect ratios, train vs test (aggregates only):
face box w/h (28 face pts), hand palm w/h (index MCP-pinky MCP width vs wrist-middle MCP height), shoulder width / face width,
and pose-nose vs face-centre horizontal slope across frames."""
import numpy as np, nsl
t1, t2, test, *_, cache = nsl.setup()
FACE = list(range(49, 77))
def clip(sid):
    x, m = cache[int(sid)]; x = x[..., :2].astype(np.float32); r = {}
    fm = m[:, FACE].all(1)
    if fm.sum() >= 3:
        f = x[fm][:, FACE]; r["face_wh"] = np.median(np.ptp(f[..., 0], 1) / (np.ptp(f[..., 1], 1) + 1e-6))
        sm = fm & m[:, 1] & m[:, 2]
        if sm.sum() >= 3:
            r["shw_facew"] = np.median(np.abs(x[sm, 1, 0] - x[sm, 2, 0]) / (np.ptp(x[sm][:, FACE, 0], 1) + 1e-6))
    for w0 in (7, 28):  # palm: index MCP (w0+5), pinky MCP (w0+17), middle MCP (w0+9)
        hm = m[:, w0] & m[:, w0 + 5] & m[:, w0 + 17] & m[:, w0 + 9]
        if hm.sum() >= 3:
            wv = np.linalg.norm(x[hm, w0 + 5] - x[hm, w0 + 17], axis=1); hv = np.linalg.norm(x[hm, w0 + 9] - x[hm, w0], axis=1)
            r.setdefault("palm_wh", []).append(np.median(wv / (hv + 1e-6)))
            # horizontal vs vertical extent of the whole hand, orientation-dependent but comparable on average
            h = x[hm][:, w0:w0 + 21]; r.setdefault("hand_xy", []).append(np.median(np.ptp(h[..., 0], 1) / (np.ptp(h[..., 1], 1) + 1e-6)))
    for k in ("palm_wh", "hand_xy"):
        if k in r: r[k] = float(np.mean(r[k]))
    return r
for name, ids in (("train T2", t2.sequence_id.sample(400, random_state=0)), ("train T1", t1.sequence_id),
                  ("test T2", test.sequence_id[test.task_type == "recognition"]), ("test T1", test.sequence_id[test.task_type == "translation"])):
    rs = [clip(s) for s in ids]
    out = {k: np.median([r[k] for r in rs if k in r]) for k in ("face_wh", "palm_wh", "hand_xy", "shw_facew")}
    print(f"{name:9s}: " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()))
