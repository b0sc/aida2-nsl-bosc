"""19 Dec: build the internal data-visualisation PDF from work/viz_data.pkl (run with: uv run --with matplotlib --with numpy python viz_plot.py)."""
import pickle, textwrap, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D = pickle.load(open(sys.argv[1], "rb")); OUT = sys.argv[2]
TR, TE, SM, GR = "#3a6ea5", "#d1495b", "#2a9d8f", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
CONF = "INTERNAL - Team BOSC - NDA: competition data, do not share outside the team. No sign labels or phrases are shown."

def page(pdf, title, text, build=None, figsize=(11.69, 8.27), text_h=0.22):
    fig = plt.figure(figsize=figsize)
    fig.text(0.04, 0.955, title, fontsize=15, fontweight="bold")
    fig.text(0.04, 0.012, CONF, fontsize=6.5, color=GR)
    if text:
        y = 0.92
        for para in text.split("\n"):
            for line in textwrap.wrap(para, 175) or [""]:
                fig.text(0.04, y, line, fontsize=8.6, va="top"); y -= 0.022
        top = y - 0.01
    else:
        top = 0.92
    if build: build(fig, top)
    pdf.savefig(fig); plt.close(fig)

def skel(ax, r, t, pose_col=GR, alpha=1.0, mark_pose=False):
    po, lh, rh, fa = r["pose"][t], r["left_hand"][t], r["right_hand"][t], r["face"][t]
    if np.abs(fa).sum() > 0: ax.scatter(fa[:, 0], fa[:, 1], s=0.3, c="#c7a46b", alpha=0.6 * alpha)
    if np.abs(po).sum() > 0:
        for a, b in POSE: ax.plot(po[[a, b], 0], po[[a, b], 1], c=pose_col, lw=1.5, alpha=alpha)
        if mark_pose: ax.scatter(po[[0, 15, 16], 0], po[[0, 15, 16], 1], s=18, c=TE, marker="x", zorder=5)
    for h, c in ((lh, "#1f77b4"), (rh, "#ff7f0e")):
        if np.abs(h).sum() > 0:
            for a, b in HAND: ax.plot(h[[a, b], 0], h[[a, b], 1], c=c, lw=0.9, alpha=alpha)
    ax.set_aspect("equal"); ax.invert_yaxis() if not ax.yaxis_inverted() else None; ax.set_xticks([]); ax.set_yticks([])

def filmstrip(fig, top, ex, rows):
    n = 8
    for ri, (name, mark) in enumerate(rows):
        r = ex[name]["raw"]; T = len(r["pose"]); act = np.where((np.abs(r["left_hand"]).sum((1, 2)) + np.abs(r["right_hand"]).sum((1, 2))) > 0)[0]
        lo, hi = (act[0], act[-1]) if len(act) else (0, T - 1); idx = np.linspace(lo, hi, n).astype(int)
        h = (top - 0.06) / len(rows)
        for k, t in enumerate(idx):
            ax = fig.add_axes([0.04 + k * 0.118, top - (ri + 1) * h + 0.01, 0.112, h - 0.03])
            skel(ax, r, t, mark_pose=mark); ax.set_xlim(0, 1); ax.set_ylim(1.15, -0.05)
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#cccccc", lw=0.6, ls="--"))
            ax.set_title(f"frame {t}/{T}", fontsize=7, fontweight="normal")
            if k == 0: ax.set_ylabel(name, fontsize=8.5)

with PdfPages(OUT) as pdf:
    # 1 title
    page(pdf, "AiDA NSL Final - what the data looks like and how our models see it",
         "Team BOSC, 19 December 2026. Internal visual companion to 'NSL data characteristics'. Every plot is drawn from the competition landmark files. "
         "Skeleton panels show a few anonymous example clips (no labels); all other panels are distributions.\n\n"
         "Contents: 1 Dataset at a glance - 2 The skeleton we use - 3-4 Filmstrips (\"animation\"): training vs test for the two main test signers - "
         "5 Broken pose landmarks - 6 Turned cameras (yaw) - 7 Landmark jitter - 8 Depth (z) convention - 9 Framing and off-frame hands - "
         "10 Coordinate ranges - 11 Repair walk-through on one test clip - 12 PCA: how far test sits from train - 13 Models - 14 Results - 15 Summary.\n\n"
         "Colour key used throughout: blue = training, red = test, green = test after smoothing; in skeletons, blue hand = left-hand model, orange hand = right-hand model, "
         "grey = pose model, tan dots = face mesh, red x = pose points that are misregistered in test.")
    # 2 dataset at a glance
    def b2(fig, top):
        S = D["signers"]; ix = np.arange(len(S)); w = 0.2
        ax = fig.add_axes([0.05, top - 0.36, 0.42, 0.33])
        for k, (key, c, lab) in enumerate((("trT2", TR, "train T2"), ("trT1", "#7fa7d1", "train T1"), ("teT2", TE, "test T2"), ("teT1", "#ef9aa5", "test T1"))):
            ax.bar(ix + (k - 1.5) * w, [s[key] for s in S], w, color=c, label=lab)
        ax.set_xticks(ix, [f"s{s['i']}" for s in S]); ax.set_title("Clips per signer"); ax.legend(frameon=False, fontsize=7)
        ax = fig.add_axes([0.55, top - 0.36, 0.4, 0.33]); v, c = np.unique(D["clips_per_class"], return_counts=True)
        ax.bar(v, c, color=TR); ax.set_title("T2: training clips per sign class (1,498 classes)"); ax.set_xlabel("clips in class"); ax.set_ylabel("classes")
        for a, b in zip(v, c): ax.text(a, b, str(b), ha="center", va="bottom", fontsize=7)
        ax = fig.add_axes([0.05, 0.07, 0.27, top - 0.5]); v, c = np.unique(D["words_per_phrase"], return_counts=True)
        ax.bar(v, c, color=TR); ax.set_title("T1: words per phrase (281 clips)"); ax.set_xlabel("words")
        ax = fig.add_axes([0.38, 0.07, 0.25, top - 0.5]); f = D["word_freq"]
        ax.loglog(np.arange(1, len(f) + 1), f, c=TR); ax.set_title("T1: word frequency (697 types)"); ax.set_xlabel("rank"); ax.set_ylabel("count")
        ax = fig.add_axes([0.7, 0.07, 0.27, top - 0.5]); ks = list(D["len"])
        bp = ax.boxplot([D["len"][k] for k in ks], showfliers=False, patch_artist=True)
        for p_, k in zip(bp["boxes"], ks): p_.set_facecolor(TR if "train" in k else TE); p_.set_alpha(0.6)
        ax.set_xticks(range(1, 5), ks, fontsize=7); ax.set_title("Clip length (frames)")
    page(pdf, "1. Dataset at a glance",
         "T2 (isolated signs): 1,737 training clips over 1,498 classes - 89% of classes have a single example, so recognition is one-shot retrieval. "
         "T1 (sentences): 281 clips with 279 distinct phrases; phrases are short (median 4 words) and the vocabulary has a long tail. "
         "10 signers in training, 5 in test - but test is effectively two people: signer 4 recorded 81% of T2 test and signer 7 84% of T1 test. "
         "Test T2 clips are a little longer than training (median 118 vs 98 frames); T1 lengths match.", b2)
    # 3 skeleton anatomy
    def b3(fig, top):
        r = D["examples"]["train T2 signer 4"]["raw"]; t = int(np.argmax((np.abs(r["left_hand"]).sum((1, 2)) > 0) * 1 + (np.abs(r["right_hand"]).sum((1, 2)) > 0)))
        ax = fig.add_axes([0.05, 0.06, 0.42, top - 0.08]); skel(ax, r, t)
        po = r["pose"][t]; ax.scatter(po[[0, 11, 12, 13, 14, 15, 16], 0], po[[0, 11, 12, 13, 14, 15, 16], 1], s=25, c="k", zorder=6)
        ax.set_title("Raw frame: pose 33, hands 21+21, face mesh")
        x, m = D["examples"]["train T2 signer 4"]["cache"]; tt = min(t, len(x) - 1)
        ax = fig.add_axes([0.55, 0.06, 0.42, top - 0.08])
        for sl, c, lab in ((slice(0, 7), GR, "pose 7 (nose, shoulders, elbows, wrists)"), (slice(7, 28), "#1f77b4", "left hand 21"), (slice(28, 49), "#ff7f0e", "right hand 21"), (slice(49, 77), "#c7a46b", "face 28 (lips, eyes, brows)")):
            v = x[tt, sl][m[tt, sl]]; ax.scatter(v[:, 0], v[:, 1], s=12, c=c, label=lab)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.axhline(0, c="#ddd", lw=0.5); ax.axvline(0, c="#ddd", lw=0.5); ax.set_title("77 joints used (centre 0, unit = shoulder width)")
    page(pdf, "2. The skeleton we use",
         "Each clip is a sequence of MediaPipe Holistic frames: 33 pose points, 21 points per hand (separate hand model), and a face mesh. We keep 77 joints - 7 pose, 42 hand, "
         "28 face - and normalise each clip by its shoulder centre and width. The model input per frame (592 values) is position + velocity of all 77 joints plus hand-local "
         "coordinates; the T1 models add 30 finger-angle features. Since 17 December the 7 pose points are masked out (they are broken in test, page 5).", b3)
    # 4-5 filmstrips
    page(pdf, "3. Filmstrip (animation): T2, signer 4 - training clip vs test clip",
         "Eight evenly spaced frames from the hand-active part of one anonymous training clip (top) and one test clip (bottom) of the same signer, in raw image coordinates "
         "(dashed box = the video frame). In the test clip, look at the pose skeleton (grey, red x): its nose and wrists do not sit on the face and hands - the pose model is "
         "misregistered. The face also looks narrower (camera turned 24 degrees) and sits higher in the frame (camera higher).",
         lambda fig, top: filmstrip(fig, top, D["examples"], [("train T2 signer 4", False), ("test T2 signer 4", True)]))
    page(pdf, "4. Filmstrip (animation): T1 sentences, signer 7 - training clip vs test clip",
         "Same view for the main T1 test signer. In test this signer is about 1.3x closer to the camera and the camera is turned about 37 degrees: hands leave the bottom "
         "and side of the frame far more often (page 9) and the pose skeleton again misses the hands.",
         lambda fig, top: filmstrip(fig, top, D["examples"], [("train T1 signer 7", False), ("test T1 signer 7", True)]))
    # 6 pose misregistration
    def b6(fig, top):
        ax = fig.add_axes([0.06, 0.08, 0.4, top - 0.12]); g = D["wristgap"]; bins = np.logspace(-2.5, 1, 50)
        ax.hist(g["train"][np.isfinite(g["train"])], bins, color=TR, alpha=0.7, label="train"); ax.hist(g["test"][np.isfinite(g["test"])], bins, color=TE, alpha=0.7, label="test")
        ax.set_xscale("log"); ax.set_xlabel("pose-model wrist to hand-model wrist distance (shoulder widths, per-clip median)"); ax.set_ylabel("clips"); ax.legend(frameon=False)
        ax.set_title("Two models should agree on where the wrist is")
        r = D["examples"]["test T2 signer 4"]["raw"]; act = np.where(np.abs(r["right_hand"]).sum((1, 2)) > 0)[0]; t = int(act[len(act) // 2]) if len(act) else 0
        ax = fig.add_axes([0.55, 0.08, 0.4, top - 0.12]); skel(ax, r, t, mark_pose=True); ax.set_xlim(-0.2, 1.2); ax.set_ylim(1.2, -0.1)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#cccccc", lw=0.6, ls="--")); ax.set_title("Test frame: pose wrists (red x) far from the hands")
    page(pdf, "5. Broken pose landmarks in test",
         "In training the pose-model wrist and the hand-model wrist agree to about 0.07 shoulder widths (per-clip median); in test they are about 2.1 shoulder widths apart. Per clip the pose "
         "wrists and nose follow one transform (x squashed to ~0.55 plus a ~2 shoulder-width offset), and the pose shoulders are off by ~0.4 shoulder widths relative to the face. "
         "Pose visibility scores stay at 1.0, so the files give no warning. Fix: drop nose, elbows and wrists (no-pose models) and re-anchor the shoulders on the face (shoulder repair).", b6)
    # 7 yaw
    def b7(fig, top):
        for k, (nm, v) in enumerate(D["yaw"].items()):
            ax = fig.add_axes([0.06 + k * 0.48, 0.1, 0.4, top - 0.14]); bins = np.linspace(-60, 60, 49)
            ax.hist(v["train"], bins, color=TR, alpha=0.7, label=f"train (median {np.median(v['train']):+.0f} deg)", density=True)
            ax.hist(v["test"], bins, color=TE, alpha=0.7, label=f"test (median {np.median(v['test']):+.0f} deg)", density=True)
            ax.set_title(nm); ax.set_xlabel("head yaw from the 3D face plane (degrees)"); ax.legend(frameon=False)
    page(pdf, "6. Turned cameras (yaw)",
         "Head yaw estimated per clip from the normal of the 3D face points. Training clips are near frontal; test clips of the same people are filmed from the side: "
         "-24 degrees for signer 4 (T2), +37 degrees for signer 7 (T1). This narrows the face, rotates the palm-orientation features used by DTW, and - because everything is "
         "divided by the (foreshortened) shoulder width - stretches test clips vertically by 1/cos(yaw) (+12% / +22%). Fixes: de-yaw for the DTW palm features (X22); "
         "full 3D de-yaw for T1 after the depth fix (X24b, pending CV).", b7)
    # 8 jitter
    def b8(fig, top):
        for k, (nm, v) in enumerate(D["Dk"].items()):
            ax = fig.add_axes([0.06 + k * 0.32, 0.1, 0.27, top - 0.14])
            for key, c in (("train", TR), ("test", TE), ("test smoothed", SM)):
                ks, d = v[key]; ax.plot(ks, d, "o-", c=c, label=key)
            ax.set_xlabel("frame gap k"); ax.set_ylabel("mean face-shape change (face heights)"); ax.set_title(nm); ax.legend(frameon=False); ax.set_ylim(0)
        x, m = D["repairs"]["raw cache"]; xs, _ = D["repairs"]["+ smoothing"]; j = 28 + 8
        ok = m[:, j]; t = np.arange(len(x))
        ax = fig.add_axes([0.72, 0.1, 0.25, top - 0.14]); ax.plot(t[ok], x[ok, j, 0], c=TE, lw=0.8, label="test raw"); ax.plot(t[ok], xs[ok, j, 0], c=SM, lw=1.4, label="smoothed (sigma 1)")
        ax.set_title("Right index fingertip x, one test clip"); ax.set_xlabel("frame"); ax.legend(frameon=False)
    page(pdf, "7. Landmark jitter",
         "Structure function: how much the (centred) face shape changes between frames k apart. In training it grows with k, as real motion does. In test it is flat and "
         "4-9x higher - white noise from per-frame detection (lower resolution / compressed video). Fingertips on a still hand jitter 0.30 vs 0.04 face heights. "
         "A Gaussian smoothing over time (sigma 1 frame, within runs of present frames) brings test jitter back to the training level (green). Validated on jittered "
         "hold-outs: T2 0.163 -> 0.175, T1 0.133 -> 0.136; harmless on clean clips. In X23.", b8)
    # 9 depth
    def b9(fig, top):
        for k, (nm, idx, lim) in enumerate((("hand wrist z (raw)", 0, 0.35), ("per-frame mean face z (raw)", 1, 0.35))):
            ax = fig.add_axes([0.06 + k * 0.48, 0.1, 0.4, top - 0.14]); bins = np.linspace(-lim, lim, 71)
            a, b = D["z"]["train"][idx], D["z"]["test"][idx]
            ax.hist(np.clip(a, -lim, lim), bins, color=TR, alpha=0.7, density=True, label=f"train ({np.mean(np.abs(a) < 1e-6):.0%} exactly 0)")
            ax.hist(np.clip(b, -lim, lim), bins, color=TE, alpha=0.7, density=True, label=f"test ({np.mean(np.abs(b) < 1e-6):.0%} exactly 0)")
            ax.set_yscale("log"); ax.set_title(nm); ax.legend(frameon=False)
    page(pdf, "8. Depth (z) stored differently in test",
         "Training files store each hand's depth relative to its own wrist (wrist z is exactly 0 in every frame) and centre the face depth in every frame. Test files do "
         "neither: wrist depth is absolute (0.03-0.19) and wobbles, and the face depth carries a per-signer offset. The models read absolute depth and its velocity, so test "
         "clips feed them values never seen in training. Fix (training-convention depth, test only; training clips unchanged): X24a, Kaggle CV pending.", b9)
    # 10 framing
    def b10(fig, top):
        for k, key in enumerate(("train", "test")):
            ax = fig.add_axes([0.06 + k * 0.46, 0.08, 0.38, top - 0.11]); v = D["handpos"][key]
            ax.hist2d(v[:, 0], v[:, 1], bins=[np.linspace(-0.1, 1.2, 60), np.linspace(-0.1, 1.3, 60)], cmap="Blues" if key == "train" else "Reds", cmin=1)
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="k", lw=1)); ax.invert_yaxis(); ax.set_aspect("equal")
            out = np.mean((v[:, 1] > 1) | (v[:, 0] > 1) | (v[:, 0] < 0)); ax.set_title(f"signer 7 T1 {key}: hand points in the image ({out:.0%} outside the frame)")
    page(pdf, "9. Framing and off-frame hands (T1, signer 7)",
         "Where the fingertips and wrists fall in the video frame (black box). In test the camera is higher and closer: the hands sit lower in the image and leave the "
         "frame much more often (MediaPipe then extrapolates landmarks outside [0, 1]). Bottom-edge contacts 39% vs 24% of hand frames, side-edge 11% vs 0.1%. Not yet addressed.", b10)
    # 11 coordinate ranges
    def b11(fig, top):
        groups = ("pose", "left_hand", "right_hand", "face")
        for k, ax_i in enumerate(range(3)):
            ax = fig.add_axes([0.06 + k * 0.32, 0.08, 0.27, top - 0.12]); data, cols, labs = [], [], []
            for g in groups:
                for split, c in (("train", TR), ("test", TE)):
                    data.append(D["coords"][split][g][:, ax_i]); cols.append(c); labs.append(f"{g.replace('_hand', ' hand')}\n{split}")
            bp = ax.boxplot(data, whis=(1, 99), showfliers=False, patch_artist=True, orientation="horizontal")
            for p_, c in zip(bp["boxes"], cols): p_.set_facecolor(c); p_.set_alpha(0.6)
            ax.set_yticks(range(1, len(labs) + 1), labs, fontsize=6.5); ax.set_title(f"raw {'xyz'[ax_i]} (box = quartiles, whiskers = 1st-99th pct)")
            if ax_i < 2: ax.axvspan(0, 1, color="#eeeeee", zorder=0)
    page(pdf, "10. Coordinate ranges (raw MediaPipe values)",
         "x and y are image-normalised (grey band = inside the frame); z is relative depth. Test pose points spread far outside the frame (x from -0.7 to 1.5 at the 1st/99th "
         "percentile) - the misregistration. Test hand and face depth spread 2-5x wider - the depth convention. The test face sits higher in the image - the higher camera.", b11)
    # 12 repairs walkthrough
    def b12(fig, top):
        R = D["repairs"]; ks = list(R); x0, m0 = R["raw cache"]
        act = np.where(m0[:, 28])[0]; t = int(act[len(act) // 2]) if len(act) else len(x0) // 2
        allv = np.concatenate([R[k_][0][t][R[k_][1][t]][:, :2] for k_ in ks]); XL = (allv[:, 0].min() - 0.2, allv[:, 0].max() + 0.2); YL = (allv[:, 1].min() - 0.2, allv[:, 1].max() + 0.2)
        for k, key in enumerate(ks):
            x, m = R[key]; ax = fig.add_axes([0.03 + k * 0.193, 0.3, 0.18, top - 0.33])
            for sl, c in ((slice(1, 3), "k"), (slice(7, 28), "#1f77b4"), (slice(28, 49), "#ff7f0e"), (slice(49, 77), "#c7a46b")):
                v = x[t, sl][m[t, sl]]; ax.scatter(v[:, 0], v[:, 1], s=8, c=c)
            for a, b in HAND:
                for off, c in ((7, "#1f77b4"), (28, "#ff7f0e")):
                    if m[t, off]: ax.plot(x[t, [off + a, off + b], 0], x[t, [off + a, off + b], 1], c=c, lw=0.7)
            ax.set_aspect("equal"); ax.set_xlim(*XL); ax.set_ylim(YL[1], YL[0]); ax.set_title(key, fontsize=9); ax.axhline(0, c="#eee"); ax.axvline(0, c="#eee")
            ax2 = fig.add_axes([0.03 + k * 0.193, 0.07, 0.18, 0.18]); ok = m[:, 28]
            ax2.plot(np.where(ok)[0], x[ok, 28, 2], c=TE if k == 0 else SM, lw=0.8); ax2.set_title("right wrist z over time", fontsize=7, fontweight="normal"); ax2.set_ylim(-0.5, 1.5)
    page(pdf, "11. Repair walk-through on one test clip (model coordinates)",
         "The same test frame after each repair, in the shoulder-normalised coordinates the models see (black = shoulders, origin = shoulder centre). Shoulder repair moves "
         "hands+face to where that signer's face says the shoulders are; smoothing removes jitter (bottom: wrist depth track); the depth fix makes the wrist depth constant "
         "as in training; 3D de-yaw rotates the hand shapes and face back towards a frontal view.", b12)
    # 13 PCA
    def b13(fig, top):
        p = D["pca"]
        for k, key in enumerate(("test X20 inputs", "test + depth fix")):
            ax = fig.add_axes([0.05 + k * 0.32, 0.08, 0.28, top - 0.12])
            ax.scatter(p["train"][:, 0], p["train"][:, 1], s=6, c=TR, alpha=0.5, label="signer 4 train")
            ax.scatter(p[key][:, 0], p[key][:, 1], s=8, c=TE, alpha=0.7, label=key)
            ax.scatter(*p["train"][:, :2].mean(0), s=120, c=TR, marker="*", edgecolor="k"); ax.scatter(*p[key][:, :2].mean(0), s=120, c=TE, marker="*", edgecolor="k")
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(frameon=False, fontsize=7); ax.set_title(key)
        ax = fig.add_axes([0.72, 0.08, 0.25, top - 0.12])
        gaps = [np.linalg.norm((p[k].mean(0) - p["train"].mean(0)) / p["train"].std(0)) for k in ("test X20 inputs", "test + depth fix")]
        ax.bar(["X20 inputs", "+ depth fix"], gaps, color=[TE, SM]); ax.set_title("train-test centroid gap, top-10 PCs (sd)")
        for i, g in enumerate(gaps): ax.text(i, g, f"{g:.2f}", ha="center", va="bottom")
    page(pdf, "12. PCA: how far test sits from train in the models' embedding space",
         "PCA of the T2 ensemble embeddings fitted on signer 4's training clips (each dot = one clip; stars = centroids). Raw landmark statistics separate train from test "
         "almost perfectly (classifier AUC 0.96-0.97); the learned embeddings much less (AUC 0.68-0.70). The depth fix pulls signer 4's test clips closest to training "
         "(AUC 0.686 -> 0.603); for signer 7 (T1) the depth fix plus 3D de-yaw does (0.680 -> 0.598). Embedding variance is spread thinly (top-10 PCs ~18%).", b13)
    # 14 models
    def b14(fig, top):
        ax = fig.add_axes([0.04, top - 0.34, 0.45, 0.32]); ax.axis("off")
        rows = [["Encoder", "Parameters", "Input / frame", "Used for"]]
        use = {"convtf": "T2 (18 incl. CosFace) + T1 (6)", "gru": "T1 (5)", "conformer": "T1 (4)", "tcn": "T1 (4)", "stgcn": "tested, not used"}
        nm = {"convtf": "Conv1D + Transformer", "gru": "BiGRU", "conformer": "Conformer", "tcn": "TCN", "stgcn": "ST-GCN"}
        for k, (n, din) in D["params"].items(): rows.append([nm[k], f"{n/1e6:.2f} M" if n else "-", str(din), use[k]])
        tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper left", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.6)
        ax.set_title("Encoders (embedding size 256, attention pooling)", loc="left")
        ax = fig.add_axes([0.52, 0.06, 0.45, top - 0.08]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 12)
        boxes = [(5, 11, "77-joint landmarks (pose masked)\n+ test repairs: shoulder, smoothing, (depth, de-yaw)"),
                 (2.5, 8.6, "T2: 12 no-pose + 12 CosFace\nencoders -> centred cosine kNN"), (7.5, 8.6, "T1: 19 encoders (4 types)\n-> bag-of-words head"),
                 (2.5, 6.0, "+ angle-DTW re-ranking\n(finger bends, palm normals,\nde-yawed queries)"), (7.5, 6.0, "phrase posterior over ~280\ntraining phrases + angle-DTW"),
                 (2.5, 3.4, "predicted sign\n(0.4 acc + 0.6 macro-F1)"), (7.5, 3.4, "MBR pick: maximise expected\nBLEU/ROUGE-L/chrF++"),
                 (5, 1.0, "S = 0.5 T1 + 0.5 T2")]
        for x, y, t in boxes:
            ax.text(x, y, t, ha="center", va="center", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.4", fc="#f4f6fa", ec="#8aa"))
        for (x0, y0), (x1, y1) in (((5, 10.3), (2.5, 9.4)), ((5, 10.3), (7.5, 9.4)), ((2.5, 7.9), (2.5, 6.9)), ((7.5, 7.9), (7.5, 6.9)), ((2.5, 5.1), (2.5, 4.1)), ((7.5, 5.1), (7.5, 4.1)), ((2.5, 2.8), (5, 1.5)), ((7.5, 2.8), (5, 1.5))):
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="#667"))
        ax.set_title("Pipeline of the current candidates (X23 / X24)")
        ax = fig.add_axes([0.04, 0.06, 0.45, top - 0.44]); ax.axis("off")
        txt = ("Training: 200 epochs, strong augmentation (speed 0.7-1.3x, crop, rotation, scale, noise, joint/time masking), test-shift augmentation; "
               "T2 encoders start from ASL (ISLR) pretraining, T1 encoders are trained from scratch (competition rule). CosFace = cosine-margin sign head "
               "(s 30, m 0.2). Each model also has a word head used for T1. Validation: 5-fold repeated-class hold-outs with simulated test corruptions.")
        ax.text(0, 1, "\n".join(textwrap.wrap(txt, 95)), va="top", fontsize=8.3)
    page(pdf, "13. Models", "", b14)
    # 15 results
    def b15(fig, top):
        ax = fig.add_axes([0.06, 0.1, 0.4, top - 0.14]); subs = ["X3", "X13", "X14", "X15", "X20"]; sc = [None, None, 0.1488, 0.1509, 0.1656]
        names = ["X14\nno-pose", "X15\n12 T2 + 6 T1", "X20\nshoulder repair,\nCosFace, mixed T1"]; vals = [0.1488, 0.1509, 0.1656]
        ax.bar(names, vals, color=[TR, TR, TE]); ax.set_ylim(0.13, 0.175); ax.set_title("Public leaderboard (submitted)")
        for i, v in enumerate(vals): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom")
        ax = fig.add_axes([0.53, 0.1, 0.44, top - 0.14]); ax.axis("off")
        rows = [["Change (validation)", "Before", "After"], ["Shoulder repair (T2, shifted)", "0.175", "0.190"], ["CosFace fused (T2)", "0.178", "0.187"],
                ["Mixed T1 encoders + hand trim", "0.134", "0.144"], ["DTW de-yaw (T2, turned)", "0.183", "0.184"], ["Smoothing (T2, jittered)", "0.163", "0.175"],
                ["Smoothing (T1, jittered)", "0.133", "0.136"], ["Contrastive loss (T2)", "0.158", "0.107-0.120"], ["Sign spotting (T1)", "0.139", "0.143"],
                ["Hubness correction (T2)", "0.178", "0.176"]]
        tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper left", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.5)
        ax.set_title("What helped and what did not (local validation, component scores)", loc="left")
    page(pdf, "14. Results", "Candidates not yet submitted: X21 (12 CosFace), X21t (+4 T1), X22 (+DTW de-yaw), X23 (+smoothing), X24a (+depth fix), X24b (+T1 3D de-yaw). "
         "Projected X23 about 0.17 public; differences below ~0.01 are within leaderboard noise (37 T2 + 15 T1 public clips).", b15)
    # 16 summary
    page(pdf, "15. Summary: the character of this data",
         "1. Tiny and one-shot. 1,498 sign classes with mostly one example; 281 sentence clips with 279 distinct phrases. Recognition is nearest-neighbour retrieval; "
         "translation can only return a training phrase.\n"
         "2. Two test people. Signer 4 (T2) and signer 7 (T1) make up >80% of each task's test set, and both appear in training - so the problem is not new signers but "
         "a new recording setup for known signers.\n"
         "3. A different recording setup in test, measured ten ways: broken pose model (wrists ~2 shoulder widths off), shoulders offset ~0.4, cameras turned 24-37 degrees, "
         "4-9x landmark jitter, a different depth convention, camera tilt up to 14 degrees for two small signers, a higher and closer camera with hands leaving the frame, "
         "wider hand layout, 2x hand-presence flicker, 12-22% shorter signing.\n"
         "4. Reliable parts: hand and face models (shapes, proportions, handedness, frame rate, scale all match training). Our models therefore drop the pose points, "
         "re-anchor on the face, and repair the test clips before matching.\n"
         "5. Leaderboard noise: about 37 T2 and 15 T1 public clips; one T1 clip is worth ~1.4 points of final score, so we choose by validation, not by public score.")
print("wrote", OUT)
