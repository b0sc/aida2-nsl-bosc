"""Build a private Kaggle GPU script kernel that runs nsl.py jobs on aida-2026-nsl-final data.

usage: python make_kernel.py OUT_DIR SLUG "JOB ARGS" ["JOB ARGS" ...]
Each JOB ARGS string is the nsl.py argument list, e.g. "full --epochs 200 --arch stgcn --out sub_B.csv".
Leading NAME=VALUE words become environment variables; "INIT:multi_d256" = that .pt file from an attached pretraining kernel.
Competition data only, internet off, private. Outputs (submissions, cv json, logs) land in /kaggle/working.
"""
import base64
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
out, slug, jobs = Path(sys.argv[1]), sys.argv[2], [j.split() for j in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
code = base64.b64encode((HERE / "nsl.py").read_bytes()).decode()
src = f'''# Team BOSC - AiDA 2026 NSL final. MIT licence. Private; competition data only, no internet.
import base64, glob, os, pathlib, subprocess, sys, time
W = pathlib.Path("/kaggle/working"); CODE = W / "code"; CODE.mkdir(exist_ok=True)
(CODE / "nsl.py").write_bytes(base64.b64decode("{code}"))
data = pathlib.Path(sorted(glob.glob("/kaggle/input/**/metric.py", recursive=True))[0]).parent
env = dict(os.environ, NSL_DATA=str(data), NSL_WORK=str(W / "work"), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1")
subprocess.run(["nvidia-smi"]); print("cpus", os.cpu_count(), "data", data.name, flush=True)
t = time.time()
r = subprocess.run([sys.executable, "-u", "nsl.py", "prep"], cwd=CODE, env=env); assert r.returncode == 0
jobs = {json.dumps(jobs)}
pts = {{p.stem: str(p) for p in pathlib.Path("/kaggle/input").glob("**/*.pt")}}  # pretrained encoders (T2 use only)
envs = [dict(x.split("=", 1) for x in j if x.split("=")[0].isupper() and "=" in x) for j in jobs]
jobs = [[pts[x[5:]] if x.startswith("INIT:") else x for x in j if not (x.split("=")[0].isupper() and "=" in x)] for j in jobs]
import torch; n_gpu = torch.cuda.device_count(); print("gpus", n_gpu, "weights", sorted(pts), "envs", envs, flush=True)
procs = []
for i, j in enumerate(jobs):
    print("=== START", " ".join(j), flush=True)
    jw = W / f"work{{i}}"; jw.mkdir(exist_ok=True); (jw / "cache.pt").symlink_to(W / "work" / "cache.pt")  # own folder per job: jobs sharing one overwrote each other's weights on 15 Dec
    procs.append((j, subprocess.Popen([sys.executable, "-u", "nsl.py", *j], cwd=CODE, env=dict(env, NSL_WORK=str(jw), CUDA_VISIBLE_DEVICES=str(i % max(n_gpu, 1)), **envs[i]),
                                      stdout=open(W / f"job{{i}}.log", "w"), stderr=subprocess.STDOUT)))
for j, p in procs:
    print(f"=== EXIT {{p.wait()}} after {{time.time() - t:.0f}}s:", " ".join(j), flush=True)
subprocess.run("rm -f work*/cache.pt; cp work*/cv_v2_*.json work*/sub_*.csv . 2>/dev/null; for f in job*.log; do echo == $f; grep -E 'est_final|wrote|Error|Traceback|epoch 200/|epoch 100/' $f | tail -12; done", shell=True, cwd=W)
print("ALL_DONE")
'''
name = slug.split("/")[-1]
(out / f"{name}.py").write_text(src)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": slug, "title": name, "code_file": f"{name}.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
    "dataset_sources": [os.environ["MK_DATASET"]] if os.environ.get("MK_DATASET") else [], "kernel_sources": [] if os.environ.get("MK_DATASET") else sorted({"siddantasodari/bosc-pretrain-multi" if "multi" in x else "siddantasodari/bosc-islr-cpu-all" for j in jobs for x in j if x.startswith("INIT:")}), "competition_sources": ["aida-2026-nsl-final"], "model_sources": [],
    "machine_shape": "NvidiaTeslaT4"}, indent=1))
print("wrote", out, len(jobs), "jobs")
