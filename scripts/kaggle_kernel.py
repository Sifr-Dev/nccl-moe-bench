#!/usr/bin/env python3
"""Kaggle 2x T4 runner for nccl-moe-bench.

Runs inside a Kaggle GPU script kernel (2x Tesla T4). Clones the public repo
and executes the distributed collective and MoE all-to-all benchmark with the
NCCL backend, then writes the raw results JSON to /kaggle/working.
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/Sifr-Dev/nccl-moe-bench.git"
WORK_DIR = "/kaggle/working/nccl-moe-bench"

print("torch/cuda probe", flush=True)
try:
    import torch

    print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(), flush=True)
    for i in range(torch.cuda.device_count()):
        print("gpu", i, torch.cuda.get_device_name(i), flush=True)
except Exception as exc:  # pragma: no cover - diagnostic path
    print("torch import failed", repr(exc), flush=True)

if not os.path.isdir(WORK_DIR):
    subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, WORK_DIR])
os.chdir(WORK_DIR)

cmd = [
    sys.executable,
    "-m",
    "nccl_moe_bench.run_all",
    "--mode",
    "kaggle",
    "--world-size",
    "2",
    "--sizes-mb",
    "1,2,4,8,16,32,64,128,256,512",
    "--dtypes",
    "float16,float32",
    "--expert-counts",
    "4,8",
    "--tokens-per-rank",
    "1024,4096,16384",
    "--hidden-dim",
    "2048",
    "--top-k",
    "2",
    "--capacity-factor",
    "1.25",
    "--warmup",
    "3",
    "--iters",
    "10",
    "--out",
    "/kaggle/working/kaggle_2xt4.json",
]
print("running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("DONE", flush=True)
