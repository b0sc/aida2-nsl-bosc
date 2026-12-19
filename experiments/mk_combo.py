s = open("handsig_cv.py").read()
s = s.replace('LAMS = (0, 0.5, 1, 2, 4, 100)', 'LAMS = (0, 1, 2, 3, 4, 6)')
old = """        for nm, Dclip in sig.items():
            Zc = zrow(np.where(has, to_class(Dclip), np.nan))
"""
new = """        Zs = {k: zrow(np.where(has, to_class(sig[k]), np.nan)) for k in ("A path L2", "B hist-int k64", "B jaccard k32")}
        combos = {"1 curve (path)": Zs["A path L2"], "2 PCA hist + jaccard": (Zs["B hist-int k64"] + Zs["B jaccard k32"]) / 2,
                  "4 curve + PCA + jaccard": (Zs["A path L2"] + Zs["B hist-int k64"] + Zs["B jaccard k32"]) / 3}
        for nm, Zc in combos.items():
"""
assert s.count(old) == 1; s = s.replace(old, new)
s = s.replace('json.dump(plotd, open("runs/handsig_plot.json", "w"))', 'json.dump(plotd, open("runs/handsig_combo_plot.json", "w"))')
open("handsig_combo_cv.py", "w").write(s)
