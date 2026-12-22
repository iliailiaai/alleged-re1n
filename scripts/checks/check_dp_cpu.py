"""Run the DP equivalence checks with CUDA hidden and one CPU thread per worker."""
import os
import pwd
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
required_user = os.environ.get("REQUIRED_CLUSTER_USER")
if required_user and pwd.getpwuid(os.getuid()).pw_name != required_user:
    raise SystemExit(f"Run checks as {required_user}")
subprocess.run(["id"], check=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", TORCHDYNAMO_DISABLE="1", PYTHONDONTWRITEBYTECODE="1",
           FLASH_ATTN_BACKEND="naive", DISABLE_FP8="1")
raise SystemExit(subprocess.call([sys.executable, "-B", "-m", "pytest", "tests/test_dp_equivalence.py",
                                 "-q", "-s", "--tb=short", *sys.argv[1:]], cwd=ROOT, env=env))
