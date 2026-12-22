"""Launch the same d22_w1664 configuration with 1 or 4 full replicas.

--dry-run only prints the resolved command/configuration; it never imports torch.
The complete historical corpus must be supplied explicitly with --data-dir.
"""
import argparse
import json
import os
import pwd
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_launch(world, gpus, data_dir, run_name, seed=None, resume_step=None, val_snapshot=None):
    profile = json.loads((ROOT / "configs/pretrain/d22_w1664_dp.json").read_text())
    settings = dict(profile["training"])
    snapshot = Path(val_snapshot).expanduser() if val_snapshot is not None else ROOT / profile["validation"]["snapshot"]
    settings["val_snapshot"] = str(snapshot.resolve())
    settings["model_tag"] = run_name
    if seed is not None:
        settings["seed"] = seed
    if resume_step is not None:
        settings["resume_from_step"] = resume_step
    tokens = settings["device_bs"] * settings["max_seq_len"] * world
    if settings["total_batch_size"] % tokens:
        raise ValueError("Global batch is not divisible by the distributed microbatch")
    devices = [x.strip() for x in gpus.split(",") if x.strip()]
    if len(devices) != world or len(set(devices)) != world:
        raise ValueError("--gpus must list exactly one distinct GPU per process")
    env = dict(profile["environment"], BASE_DATA_DIR=str(Path(data_dir).expanduser().resolve()),
               CUDA_VISIBLE_DEVICES=",".join(devices))
    venv = Path(os.environ.get("VENV_DIR", ROOT / ".venv"))
    command = [str(venv / "bin/torchrun"), "--standalone", f"--nproc_per_node={world}",
               str(ROOT / "pretrain/train.py")]
    for key, value in settings.items():
        value = str(value).lower() if isinstance(value, bool) else str(value)
        command += ["--" + key, value]
    return dict(command=command, environment=env, training=settings,
                gradient_accumulation_steps=settings["total_batch_size"] // tokens,
                world_size=world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, choices=(1, 4), default=4)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-step", type=int, default=None)
    parser.add_argument("--val-snapshot", default=None, help="override the historical validation snapshot directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    name = args.run_name or f"d22_w1664_v2_dp{args.world_size}"
    if Path(name).name != name or name in {".", ".."}:
        parser.error("--run-name must be a directory name, not a path")
    launch = build_launch(args.world_size, args.gpus, args.data_dir, name, args.seed, args.resume_step, args.val_snapshot)
    print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    required_user = os.environ.get("REQUIRED_CLUSTER_USER")
    if required_user:
        account = pwd.getpwuid(os.getuid()).pw_name
        if account != required_user:
            raise SystemExit(f"Run training as {required_user}")
    subprocess.run(["id"], check=True)
    data = Path(launch["environment"]["BASE_DATA_DIR"])
    if not data.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {data}")
    snapshot = Path(launch["training"]["val_snapshot"])
    if not (snapshot / "manifest.json").is_file():
        raise SystemExit(f"Validation snapshot does not exist: {snapshot}")
    if not Path(launch["command"][0]).is_file():
        raise SystemExit("Set VENV_DIR to the existing, verified training environment")
    checkpoints = ROOT / "base_checkpoints" / name
    if checkpoints.exists() and args.resume_step is None:
        raise SystemExit(f"Checkpoint directory already exists: {checkpoints}")
    if args.resume_step is not None and not checkpoints.is_dir():
        raise SystemExit(f"Checkpoint directory does not exist: {checkpoints}")
    # Do not inherit an accidental precision override from the calling shell.
    if os.environ.get("DISABLE_FP8"):
        raise SystemExit("Unset DISABLE_FP8 to preserve the historical FP8 configuration")
    env = os.environ.copy()
    env.update(launch["environment"])
    subprocess.run(launch["command"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
