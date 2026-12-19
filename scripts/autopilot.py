"""Detached autopilot for the 15 Dec AiDA final submissions: wait for each variant's CSV, validate, submit.

Sources: Mac runs (runs/A_convtf, runs/D_tcn) and two private Kaggle GPU kernels. A failed Kaggle kernel
is re-run on the Mac. Logs to runs/autopilot.log; submitted files listed in runs/submitted.txt.
Aggregate output only (NDA).
"""
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PY = str(HERE.parent / ".venv" / "bin" / "python")
KAGGLE = ["uvx", "--python", "3.12", "--with", "six", "kaggle"]
COMP = "aida-2026-nsl-final"
ENV = dict(os.environ, NSL_DATA=str(HERE / "data" / "final-public"), PYTHONUNBUFFERED="1")
COMMON = ["--epochs", "200", "--seeds", "3", "--strong-aug", "--angles", "--shift-aug", "--tau", "1", "--gamma", "1", "--t2-mode", "knn"]
TAIL = "200 ep x 3 seeds, strong+shift aug, finger angles; T1 length-normalised BoW retrieval (MBR tau 1); T2 kNN gallery"
V = {  # variant -> (arch, file, kernel slug or None, message)
    "A": ("convtf", "sub_A_convtf.csv", None, "Variant A: Conv1D + Transformer encoder (convtf). "),
    "D": ("tcn", "sub_D_tcn.csv", None, "Variant D: dilated residual TCN (no attention/recurrence). "),
    "B": ("stgcn", "sub_B_stgcn.csv", "siddantasodari/bosc-final-stgcn", "Variant B: ST-GCN over 77-joint skeleton graph. "),
    "C": ("gru", "sub_C_gru.csv", "siddantasodari/bosc-final-gru-conformer", "Variant C: 2-layer BiGRU encoder. "),
    "E": ("conformer", "sub_E_conformer.csv", "siddantasodari/bosc-final-gru-conformer", "Variant E: Conformer (MHSA + depthwise conv). "),
}
SUBMITTED = RUNS / "submitted.txt"
LOG = RUNS / "autopilot.log"


def log(msg):
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=ENV, cwd=HERE)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def done_set():
    return set(SUBMITTED.read_text().split()) if SUBMITTED.exists() else set()


def local_path(v):
    arch, fn, slug, _ = V[v]
    if slug is None:
        return RUNS / f"{v}_{arch}" / fn
    return RUNS / "kout" / slug.split("/")[-1] / fn


def fallback_path(v):
    arch, fn, _, _ = V[v]
    return RUNS / f"{v}_{arch}" / fn


kstate = {}  # slug -> last status
fallback_started = set()
fallback_procs = {}


def poll_kernel(slug):
    if kstate.get(slug) in ("complete", "failed"):
        return kstate[slug]
    rc, out = sh(KAGGLE + ["kernels", "status", slug], 120)
    m = re.search(r"KernelWorkerStatus\.(\w+)", out) or re.search(r'status "?(\w+)', out)
    st = (m.group(1).lower() if m else "unknown")
    if st != kstate.get(slug + "_raw"):
        log(f"kernel {slug.split('/')[-1]}: {st}")
        kstate[slug + "_raw"] = st
    if st == "complete":
        d = RUNS / "kout" / slug.split("/")[-1]
        d.mkdir(parents=True, exist_ok=True)
        rc, out = sh(KAGGLE + ["kernels", "output", slug, "-p", str(d), "-o"], 900)
        got = sorted(p.name for p in d.glob('*.csv'))
        log(f"downloaded output of {slug.split('/')[-1]} (rc {rc}): {got}")
        if got:  # retry next loop if the download failed (e.g. network lost during sleep)
            kstate[slug] = "complete"
        if slug.endswith("bosc-final-stgcn") and got and not (RUNS / "cv_stgcn_pushed").exists():
            rc2, out2 = sh(KAGGLE + ["kernels", "push", "-p", str(RUNS / "k_cv_stgcn")], 180)
            log(f"pushed CV kernel bosc-final-cv-stgcn (rc {rc2}): {out2.strip()[-120:]}")
            if rc2 == 0 and "error" not in out2.lower():
                (RUNS / "cv_stgcn_pushed").touch()
    elif st in ("error", "cancelacknowledged", "cancelrequested"):
        kstate[slug] = "failed"
    return kstate.get(slug, st)


def start_fallback(v):
    """Re-run a Kaggle variant on the Mac (only once Mac A/D training has finished, to avoid MPS contention)."""
    arch, fn, _, _ = V[v]
    d = RUNS / f"{v}_{arch}"
    d.mkdir(exist_ok=True)
    if not (d / "cache.pt").exists():
        (d / "cache.pt").symlink_to(HERE / "work" / "cache.pt")
    env = dict(ENV, NSL_WORK=str(d))
    p = subprocess.Popen([PY, "-u", "nsl.py", "full", *COMMON, "--arch", arch, "--out", fn], cwd=HERE, env=env,
                         stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT)
    fallback_procs[v] = p
    fallback_started.add(v)
    log(f"fallback: training variant {v} ({arch}) on the Mac, pid {p.pid}")


def submit(v, path):
    others = [str(local_path(o)) for o in done_set()] + [str(fallback_path(o)) for o in done_set()]
    rc, out = sh([PY, "validate_sub.py", str(path), *others], 120)
    log(f"validate {v}: {out.strip().splitlines()[-1] if out.strip() else rc}")
    if rc != 0:
        log(f"variant {v} INVALID, not submitted: {out.strip()}")
        return False
    rc, out = sh(KAGGLE + ["competitions", "submission-limits", COMP], 180)
    m = re.search(r"Remaining today:\s*(\d+)", out)
    if m and int(m.group(1)) == 0:
        log("daily limit reached; will retry after 00:00 UTC")
        return False
    rc, out = sh(KAGGLE + ["competitions", "submit", "-c", COMP, "-f", str(path), "-m", V[v][3] + TAIL], 600)
    log(f"submit {v} rc {rc}: {out.strip()[-200:]}")
    if rc == 0 and "uccess" in out:
        with SUBMITTED.open("a") as f:
            f.write(v + "\n")
        return True
    return False


def mac_busy():
    return any(p.poll() is None for p in fallback_procs.values()) or \
        subprocess.run(["pgrep", "-f", "nsl.py full.*--arch (convtf|tcn)"], capture_output=True).returncode == 0


def main():
    log(f"autopilot start; already submitted: {sorted(done_set())}")
    failed_tries = {}
    while True:
        done = done_set()
        if all(v in done for v in V):
            break
        for v, (arch, fn, slug, _) in V.items():
            if v in done:
                continue
            path = local_path(v)
            if slug and not path.exists():
                st = poll_kernel(slug)
                if st == "failed" and v not in fallback_started and not mac_busy():
                    start_fallback(v)
                if v in fallback_started:
                    path = fallback_path(v)
            if path.exists() and failed_tries.get(v, 0) < 3:
                if not submit(v, path):
                    failed_tries[v] = failed_tries.get(v, 0) + 1
        # log Mac progress every loop (aggregate lines only)
        for v in ("A", "D", *fallback_started):
            lg = RUNS / f"{v}_{V[v][0]}" / "log.txt"
            if lg.exists():
                last = [l for l in lg.read_text().splitlines() if "epoch" in l or "wrote" in l or "Error" in l]
                if last:
                    kstate.setdefault("_prog", {})
                    if kstate["_prog"].get(v) != last[-1]:
                        kstate["_prog"][v] = last[-1]
                        if "0/200" in last[-1] or "wrote" in last[-1] or "Error" in last[-1]:
                            log(f"{v}: {last[-1].strip()[:120]}")
        time.sleep(120)
    rc, out = sh(KAGGLE + ["competitions", "submissions", COMP], 180)
    log("ALL 5 SUBMITTED. Kaggle submissions:\n" + out)


if __name__ == "__main__":
    main()
