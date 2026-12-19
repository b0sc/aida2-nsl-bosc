s = open("hand_sig.py").read()
add = '''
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
'''
s = s.replace('\nif __name__ == "__main__":', add + '\nif __name__ == "__main__":')
s = s.replace('    print("hand_sig self-check OK")', '''    x = rng.normal(size=(10, 77, 3)).astype(np.float32); mm = np.ones((10, 77), bool); lf = loc_frames(x, mm); assert lf.shape == (10, 5)
    print("hand_sig self-check OK")''')
open("hand_sig.py", "w").write(s)
