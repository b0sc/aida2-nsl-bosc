"""19 Dec: hand-curve / PCA-codeword features for T2 one-shot re-rank (aggregates only, NDA).
clip_feats(xyz, m) -> dict with 'path' (L,2), 'dirh' (8), 'spd' (L), 'shape' (T',63) wrist-centred unit-scale shapes of the active hand (left mirrored)."""
import numpy as np
L = 32
def active_hand(xyz, m):
    best = None
    for a, w in ((slice(7, 28), 7), (slice(28, 49), 28)):
        pres = m[:, w]
        if pres.sum() < 2:
            continue
        p = xyz[pres, w, :2]; mot = pres.sum() * (np.linalg.norm(np.diff(p, axis=0), axis=1).sum() + 1e-3)
        if best is None or mot > best[0]:
            best = (mot, a, w)
    return best
def resample(a, n=L):
    if len(a) == 1:
        return np.repeat(a, n, 0)
    t = np.linspace(0, len(a) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(a) - 1); f = (t - i)[:, None]
    return a[i] * (1 - f) + a[j] * f
def rotate_hands(h, rot):
    """19 Dec: h (T,21,3) wrist-centred hand (left already mirrored). rot: 'none' | '2d' (wrist->middle MCP points +y in the image plane)
    | 'palm' (3D palm frame: e1 = index MCP - pinky MCP, e2 = middle MCP - wrist orthogonalised, e3 = e1 x e2)."""
    if rot == "none":
        return h
    up = h[:, 9] - h[:, 0]
    if rot == "2d":
        a = np.arctan2(up[:, 0], up[:, 1])  # angle of the up-vector from +y
        c, s_ = np.cos(a)[:, None], np.sin(a)[:, None]
        out = h.copy(); out[..., 0] = c * h[..., 0] - s_ * h[..., 1]; out[..., 1] = s_ * h[..., 0] + c * h[..., 1]
        return out
    e1 = h[:, 5] - h[:, 17]; e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-6
    e2 = up - (up * e1).sum(1, keepdims=True) * e1; e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-6
    e3 = np.cross(e1, e2)
    R = np.stack([e1, e2, e3], 1)  # (T,3,3) rows = palm axes
    return np.einsum("tij,tkj->tki", R, h)
def soft_hist(Z, centers, k, tau, null_d2):
    """19 Dec: soft codeword histogram: each frame splits weight over its 2 nearest codewords (exp(-d2/tau));
    frames whose nearest d2 > null_d2 go to a null word that is dropped (Cooper et al. 2012 style). Returns (k,) weights summing to <= 1."""
    d2 = ((Z[:, None] - centers[None]) ** 2).sum(-1); o = np.argsort(d2, 1)[:, :2]; dd = np.take_along_axis(d2, o, 1)
    w = np.exp(-(dd - dd[:, :1]) / tau); w /= w.sum(1, keepdims=True); w[dd[:, 0] > null_d2] = 0
    hst = np.zeros(k); np.add.at(hst, o.ravel(), w.ravel()); return hst / max(len(Z), 1)
def clip_feats(xyz, m, rot="none"):
    xyz = xyz.astype(np.float32); b = active_hand(xyz, m)
    if b is None:
        return None
    _, sl, w = b; pres = m[:, w]
    fm = m[:, 49:77].any(1)
    fc = np.where(fm[:, None], np.nan_to_num(np.nanmean(np.where(m[:, 49:77, None], xyz[:, 49:77], np.nan), 1)), np.nan)
    ref = np.nanmedian(fc[:, :2], 0) if fm.any() else np.zeros(2)
    p = xyz[pres, w, :2] - ref
    if w == 7:
        p[:, 0] = -p[:, 0]  # mirror left hand so both hands share one frame
    path = resample(p); v = np.diff(path, axis=0); sp = np.linalg.norm(v, axis=1)
    ang = np.arctan2(v[:, 1], v[:, 0]); dirh = np.bincount(((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8, sp, 8); dirh /= dirh.sum() + 1e-6
    h = xyz[pres][:, sl] - xyz[pres][:, sl][:, :1]
    if w == 7:
        h[..., 0] = -h[..., 0]
    h = rotate_hands(h, rot)
    h = h.reshape(len(h), -1); h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-6
    return dict(path=path, dirh=dirh, spd=resample(sp[:, None])[:, 0] / (sp.mean() + 1e-6), shape=h)

def loc_frames(xyz, m):
    """19 Dec: per-frame coarse location (Cooper et al. 2012 'location' channel): active wrist xy relative to the face centre
    (left mirrored), other wrist xy + presence flag. Returns (T',5) for frames with the active hand, or None."""
    xyz = xyz.astype(np.float32); b = active_hand(xyz, m)
    if b is None:
        return None
    _, sl, w = b; o = 28 if w == 7 else 7; pres = m[:, w]
    fm = m[:, 49:77].any(1)
    ref = np.nanmedian(np.where(m[:, 49:77, None], xyz[:, 49:77], np.nan)[fm][..., :2].reshape(-1, 2), 0) if fm.any() else np.zeros(2)
    a = xyz[pres, w, :2] - ref; op = m[pres, o]; ob = np.where(op[:, None], xyz[pres, o, :2] - ref, 0.0)
    if w == 7:
        a[:, 0] = -a[:, 0]; ob[:, 0] = -ob[:, 0]
    return np.c_[a, ob, op.astype(np.float32)]

if __name__ == "__main__":  # self-check: palm frame is invariant to a rigid 3D rotation; 2d to an in-plane rotation
    rng = np.random.default_rng(0); h = rng.normal(size=(5, 21, 3)); h -= h[:, :1]
    a = 0.6; Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(rotate_hands(h, "palm"), rotate_hands(h @ Ry.T, "palm"), atol=1e-5)
    assert np.allclose(rotate_hands(h, "2d"), rotate_hands(h @ Rz.T, "2d"), atol=1e-5)
    c = rng.normal(size=(8, 4)); hs = soft_hist(rng.normal(size=(30, 4)), c, 8, 1.0, 1e9); assert abs(hs.sum() - 1) < 1e-6
    x = rng.normal(size=(10, 77, 3)).astype(np.float32); mm = np.ones((10, 77), bool); lf = loc_frames(x, mm); assert lf.shape == (10, 5)
    print("hand_sig self-check OK")
