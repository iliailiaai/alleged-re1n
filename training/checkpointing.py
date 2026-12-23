"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from training.runtime import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def _atomic_torch_save(obj, path: str) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0, replicated_optimizer=False):
    pending_rank = meta_data.pop('_pending_gradients_rank', None) if isinstance(meta_data, dict) else None
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # Save the model state parameters
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        _atomic_torch_save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # Save the metadata dict
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.pt")
        _atomic_torch_save(meta_data, meta_path)
        logger.info(f"Saved metadata to: {meta_path}")
    # Legacy shards are rank-local; full replicated optimizer states are saved once.
    if optimizer_data is not None and (not replicated_optimizer or rank == 0):
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        _atomic_torch_save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")
    if pending_rank and not replicated_optimizer:
        os.makedirs(checkpoint_dir, exist_ok=True)
        pending_path = os.path.join(checkpoint_dir, f'pending_{step:06d}_rank{rank:d}.pt')
        _atomic_torch_save(pending_rank, pending_path)


def _parse_step_from_filename(filename: str) -> int | None:
    stem = os.path.basename(filename)
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    step_str = parts[1].split(".")[0]
    return int(step_str) if step_str.isdigit() else None


def prune_checkpoints(
    checkpoint_dir: str | Path,
    current_step: int,
    milestone_every: int = -1,
    optim_anchor_every: int = 0,
    rank: int = 0,
    is_final: bool = False,
) -> dict[str, list[int]]:
    """Prune stale rolling checkpoints and old optimizer states after a verified save.

    Retention rules:
    - Model weights (`model_*.pt`, `meta_*.pt`) are ALWAYS kept for:
      * `current_step`
      * all milestone steps (`milestone_every > 0 and step % milestone_every == 0`)
      * all steps whose optimizer state is kept (so every kept optimizer remains resumable)
      Rolling non-milestone steps older than `current_step` are deleted once a newer save exists.
    - Optimizer states (`optim_*_rank*.pt`, `pending_*_rank*.pt`):
      * When `optim_anchor_every <= 0`: kept for all remaining checkpoints (unless removed as a stale rolling step).
      * When `optim_anchor_every > 0`: kept ONLY for:
        1. `current_step` (latest resumable state)
        2. the latest anchor step `<= current_step - optim_anchor_every` (guaranteed rollback anchor ~50B back)
        3. if `current_step` is not itself an anchor, the latest anchor step `< current_step`
           (prevents deleting the most recent anchor before the next anchor is written)
    """
    if rank != 0:
        return {"removed_models": [], "removed_optims": []}

    ckpt_dir = str(checkpoint_dir)
    if not os.path.isdir(ckpt_dir):
        return {"removed_models": [], "removed_optims": []}

    model_steps: set[int] = set()
    optim_steps: set[int] = set()
    for path in glob.glob(os.path.join(ckpt_dir, "model_*.pt")):
        s = _parse_step_from_filename(path)
        if s is not None:
            model_steps.add(s)
    for pattern in ("optim_*_rank*.pt", "pending_*_rank*.pt"):
        for path in glob.glob(os.path.join(ckpt_dir, pattern)):
            s = _parse_step_from_filename(path)
            if s is not None:
                optim_steps.add(s)

    def _is_milestone(s: int) -> bool:
        if is_final and s == current_step:
            return True
        return milestone_every > 0 and s > 0 and s % milestone_every == 0

    keep_optim: set[int] = {current_step}
    if optim_anchor_every > 0:
        anchors = sorted(s for s in optim_steps if s > 0 and s % optim_anchor_every == 0 and s < current_step)
        older_anchors = [s for s in anchors if s <= current_step - optim_anchor_every]
        if older_anchors:
            keep_optim.add(older_anchors[-1])
        if current_step % optim_anchor_every != 0 and anchors:
            keep_optim.add(anchors[-1])
    else:
        # Without anchor pruning, keep optimizer states for milestones and current_step.
        keep_optim |= {s for s in optim_steps if _is_milestone(s)}

    keep_model: set[int] = {current_step} | keep_optim | {s for s in model_steps if _is_milestone(s)}

    removed_optims: list[int] = []
    for s in sorted(optim_steps - keep_optim):
        if s > current_step:
            continue
        removed_any = False
        for pattern in (f"optim_{s:06d}_rank*.pt", f"pending_{s:06d}_rank*.pt"):
            for path in glob.glob(os.path.join(ckpt_dir, pattern)):
                try:
                    os.remove(path)
                    removed_any = True
                except OSError:
                    pass
        if removed_any:
            removed_optims.append(s)

    removed_models: list[int] = []
    for s in sorted(model_steps - keep_model):
        if s > current_step:
            continue
        removed_any = False
        for pattern in (f"model_{s:06d}.pt", f"meta_{s:06d}.pt"):
            path = os.path.join(ckpt_dir, pattern)
            if os.path.exists(path):
                try:
                    os.remove(path)
                    removed_any = True
                except OSError:
                    pass
        if removed_any:
            removed_models.append(s)

    if removed_optims or removed_models:
        logger.info(
            f"Pruned checkpoints at step {current_step}: removed_optims={removed_optims}, removed_models={removed_models}"
        )
    return {"removed_models": removed_models, "removed_optims": removed_optims}


def _copy_file_atomic(src: str, dst: str, chunk_bytes: int = 8 * 1024 * 1024) -> None:
    tmp_dst = f"{dst}.tmp.{os.getpid()}"
    try:
        with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=chunk_bytes)
            fdst.flush()
            os.fsync(fdst.fileno())
        os.replace(tmp_dst, dst)
    except Exception:
        if os.path.exists(tmp_dst):
            try:
                os.remove(tmp_dst)
            except OSError:
                pass
        raise


def _write_sentinel(checkpoint_dir: str, step: int, rank: int) -> str:
    path = os.path.join(checkpoint_dir, f".done_{step:06d}_rank{rank:d}")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(b"ok\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def _wait_all_sentinels(checkpoint_dir: str, step: int, world_size: int, poll_s: float, timeout_s: float) -> bool:
    expected = [os.path.join(checkpoint_dir, f".done_{step:06d}_rank{r:d}") for r in range(world_size)]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(os.path.isfile(p) for p in expected):
            return True
        time.sleep(poll_s)
    return all(os.path.isfile(p) for p in expected)


def _cleanup_sentinels(checkpoint_dir: str, step: int, world_size: int) -> None:
    for r in range(world_size):
        p = os.path.join(checkpoint_dir, f".done_{step:06d}_rank{r:d}")
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass


def _upload_staged_checkpoint(
    stage_dir: str,
    checkpoint_dir: str,
    step: int,
    rank: int,
    world_size: int,
    milestone_every: int = -1,
    optim_anchor_every: int = 0,
    enable_prune: bool = False,
    is_final: bool = False,
    max_retries: int = 3,
    retry_backoff_s: float = 2.0,
    sentinel_poll_s: float = 0.5,
    sentinel_timeout_s: float = 1800.0,
) -> None:
    """Copy staged checkpoint files from RAM (/dev/shm) to destination atomically, then prune."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    staged_files = sorted(
        f for f in os.listdir(stage_dir) if os.path.isfile(os.path.join(stage_dir, f)) and not f.endswith(".tmp")
    )
    t0 = time.monotonic()
    try:
        for fname in staged_files:
            src = os.path.join(stage_dir, fname)
            dst = os.path.join(checkpoint_dir, fname)
            last_exc: BaseException | None = None
            for attempt in range(1, max(1, max_retries) + 1):
                try:
                    _copy_file_atomic(src, dst)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        f"Async checkpoint upload failed (rank={rank}, step={step}, file={fname}, "
                        f"attempt={attempt}/{max_retries}): {exc}"
                    )
                    if attempt < max_retries:
                        time.sleep(retry_backoff_s * attempt)
            if last_exc is not None:
                raise last_exc
            # Release RAM for this file immediately once safely committed to destination.
            try:
                os.remove(src)
            except OSError:
                pass

        if enable_prune and world_size > 1:
            _write_sentinel(checkpoint_dir, step, rank)

        dt = time.monotonic() - t0
        logger.info(
            f"Committed async checkpoint step={step} rank={rank} ({len(staged_files)} files) "
            f"to {checkpoint_dir} in {dt:.1f}s"
        )

        if enable_prune and rank == 0:
            all_ok = (
                True
                if world_size <= 1
                else _wait_all_sentinels(checkpoint_dir, step, world_size, sentinel_poll_s, sentinel_timeout_s)
            )
            if all_ok:
                prune_checkpoints(
                    checkpoint_dir,
                    current_step=step,
                    milestone_every=milestone_every,
                    optim_anchor_every=optim_anchor_every,
                    rank=0,
                    is_final=is_final,
                )
                if world_size > 1:
                    _cleanup_sentinels(checkpoint_dir, step, world_size)
            else:
                logger.error(
                    f"Timed out waiting for all {world_size} ranks to commit step {step}; "
                    f"skipping prune to preserve prior checkpoints."
                )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _default_stage_root() -> str:
    env_dir = os.environ.get("CKPT_STAGE_DIR")
    if env_dir:
        return env_dir
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return tempfile.gettempdir()


class AsyncCheckpointSaver:
    """Zero-GIL asynchronous checkpoint writer backed by RAM staging (/dev/shm) + separate OS process.

    Why a subprocess instead of a Python thread:
      `torch.save`'s C++ zipfile writer (`PyTorchFileWriter::write_record`) holds the Python GIL
      across blocking `write()` syscalls, which freezes GPU training when writing multi-GB tensors
      to NFS from a background thread. Staging `.pt` files into RAM (`/dev/shm`) and uploading them
      from an isolated child process (`subprocess.Popen`) eliminates GIL contention completely:
      training runs at 100% speed during the entire NFS upload.
    """

    def __init__(
        self,
        rank: int = 0,
        world_size: int = 1,
        stage_root: str | None = None,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
        sentinel_poll_s: float = 0.5,
        sentinel_timeout_s: float = 1800.0,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.stage_root = stage_root or _default_stage_root()
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)
        self.sentinel_poll_s = float(sentinel_poll_s)
        self.sentinel_timeout_s = float(sentinel_timeout_s)
        self._proc: subprocess.Popen | None = None
        self._last_step: int | None = None

    def wait(self, raise_on_error: bool = False) -> BaseException | None:
        if self._proc is None:
            return None
        rc = self._proc.wait()
        step = self._last_step
        self._proc = None
        self._last_step = None
        if rc != 0:
            err = RuntimeError(f"Async checkpoint uploader failed on rank {self.rank} step {step} (exit code {rc})")
            if raise_on_error:
                raise err
            return err
        return None

    def close(self, raise_on_error: bool = True) -> None:
        self.wait(raise_on_error=raise_on_error)

    def submit(
        self,
        checkpoint_dir: str | Path,
        step: int,
        model_data,
        optimizer_data,
        meta_data,
        replicated_optimizer: bool = False,
        milestone_every: int = -1,
        optim_anchor_every: int = 0,
        enable_prune: bool = False,
        is_final: bool = False,
    ) -> float:
        # Ensure previous upload finished so at most one snapshot sits in /dev/shm.
        prev_err = self.wait(raise_on_error=False)
        if prev_err is not None:
            logger.error(f"Previous async checkpoint upload failed: {prev_err}")

        t0 = time.monotonic()
        stage_dir = os.path.join(self.stage_root, f"mx_ckpt_stage_r{self.rank}_p{os.getpid()}_s{step:06d}")
        if os.path.exists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)
        os.makedirs(stage_dir, exist_ok=True)

        # Serialize directly to RAM (/dev/shm) synchronously, then release main process immediately.
        meta_copy = dict(meta_data) if isinstance(meta_data, dict) else meta_data
        save_checkpoint(
            stage_dir,
            step,
            model_data if self.rank == 0 else None,
            optimizer_data,
            meta_copy,
            rank=self.rank,
            replicated_optimizer=replicated_optimizer,
        )
        stage_s = time.monotonic() - t0

        cfg = {
            "stage_dir": stage_dir,
            "checkpoint_dir": str(checkpoint_dir),
            "step": int(step),
            "rank": self.rank,
            "world_size": self.world_size,
            "milestone_every": int(milestone_every),
            "optim_anchor_every": int(optim_anchor_every),
            "enable_prune": bool(enable_prune),
            "is_final": bool(is_final),
            "max_retries": self.max_retries,
            "retry_backoff_s": self.retry_backoff_s,
            "sentinel_poll_s": self.sentinel_poll_s,
            "sentinel_timeout_s": self.sentinel_timeout_s,
        }
        repo_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        prev_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}:{prev_py}" if prev_py else repo_root
        cmd = [sys.executable, str(Path(__file__).resolve()), "--upload-json", json.dumps(cfg)]
        self._proc = subprocess.Popen(cmd, env=env)
        self._last_step = int(step)
        return stage_s


def _cli_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Background async checkpoint uploader")
    parser.add_argument("--upload-json", required=True)
    args = parser.parse_args(argv)
    cfg = json.loads(args.upload_json)
    _upload_staged_checkpoint(**cfg)


if __name__ == "__main__":
    _cli_main()


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, replicated_optimizer=False):
    # Full replicas share one optimizer state; legacy checkpoints contain rank shards.
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.pt")
    meta_data = torch.load(meta_path, map_location=device, weights_only=False)
    expected_layout = "replicated" if replicated_optimizer else "sharded"
    if load_optimizer and meta_data.get("optimizer_layout", "sharded") != expected_layout:
        raise ValueError("Optimizer layout differs from the checkpoint; explicit conversion is required")
    optimizer_rank = 0 if replicated_optimizer else rank
    # Load the model state on CPU to avoid doubling GPU HBM during load/warmup.
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location="cpu", weights_only=False)
    # Load the optimizer state on CPU; optimizer.load_state_dict moves buffers to device after warmup.
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{optimizer_rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location="cpu", weights_only=False)
    if load_optimizer and not replicated_optimizer:
        pending_path = os.path.join(checkpoint_dir, f"pending_{step:06d}_rank{rank:d}.pt")
        if os.path.isfile(pending_path):
            meta_data["pending_gradients_rank"] = torch.load(pending_path, map_location="cpu", weights_only=False)
    return model_data, optimizer_data, meta_data


def find_last_step(checkpoint_dir: str | Path) -> int:
    checkpoint_files = glob.glob(os.path.join(str(checkpoint_dir), "model_*.pt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    return max(int(os.path.basename(f).split("_")[-1].split(".")[0]) for f in checkpoint_files)
