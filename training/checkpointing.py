"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import copy
import gc
import glob
import logging
import os
import threading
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


def _snapshot_to_cpu(obj):
    """Deep-snapshot tensors and nested containers onto isolated CPU memory."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if t.device.type != "cpu":
            return t.to(device="cpu", non_blocking=False)
        return t.clone()
    if isinstance(obj, dict):
        return {k: _snapshot_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_snapshot_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_snapshot_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


class AsyncCheckpointSaver:
    """Asynchronous checkpoint writer backed by an isolated CPU RAM staging buffer.

    On `submit()`:
      1. Waits for any previous in-flight write so at most one snapshot sits in CPU RAM.
      2. Copies model (rank 0 only), optimizer, pending gradients, and metadata into
         isolated CPU memory synchronously (~0.5-1.5s for 8B across 4 ranks) so GPU
         training can resume immediately without mutation races.
      3. Spawns a background thread that writes files atomically (`.tmp` + `os.replace`)
         with retries on transient NFS/IO errors, coordinates multi-rank completion via
         sentinel files (never touching NCCL from the background thread), prunes stale
         checkpoints on rank 0 only after every rank commits, and frees the CPU snapshot.
    """

    def __init__(
        self,
        rank: int = 0,
        world_size: int = 1,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
        sentinel_poll_s: float = 0.5,
        sentinel_timeout_s: float = 900.0,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)
        self.sentinel_poll_s = float(sentinel_poll_s)
        self.sentinel_timeout_s = float(sentinel_timeout_s)
        self._thread: threading.Thread | None = None
        self._last_error: BaseException | None = None

    def wait(self, raise_on_error: bool = False) -> BaseException | None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        err = self._last_error
        self._last_error = None
        if err is not None and raise_on_error:
            raise err
        return err

    def close(self, raise_on_error: bool = True) -> None:
        self.wait(raise_on_error=raise_on_error)

    def _write_sentinel(self, checkpoint_dir: str, step: int) -> str:
        path = os.path.join(checkpoint_dir, f".done_{step:06d}_rank{self.rank:d}")
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(b"ok\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    def _wait_all_sentinels(self, checkpoint_dir: str, step: int) -> bool:
        expected = [os.path.join(checkpoint_dir, f".done_{step:06d}_rank{r:d}") for r in range(self.world_size)]
        deadline = time.monotonic() + self.sentinel_timeout_s
        while time.monotonic() < deadline:
            if all(os.path.isfile(p) for p in expected):
                return True
            time.sleep(self.sentinel_poll_s)
        return all(os.path.isfile(p) for p in expected)

    def _cleanup_sentinels(self, checkpoint_dir: str, step: int) -> None:
        for r in range(self.world_size):
            p = os.path.join(checkpoint_dir, f".done_{step:06d}_rank{r:d}")
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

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
        # Ensure previous write finished before allocating a new CPU snapshot.
        prev_err = self.wait(raise_on_error=False)
        if prev_err is not None:
            logger.error(f"Previous async checkpoint write failed on rank {self.rank}: {prev_err}")

        t0 = time.monotonic()
        ckpt_dir = str(checkpoint_dir)
        # Only rank 0 writes model/meta; non-zero ranks only snapshot their optimizer/pending shards.
        cpu_model = _snapshot_to_cpu(model_data) if (self.rank == 0 and model_data is not None) else None
        cpu_optim = (
            _snapshot_to_cpu(optimizer_data)
            if (optimizer_data is not None and (not replicated_optimizer or self.rank == 0))
            else None
        )
        if self.rank == 0:
            cpu_meta = _snapshot_to_cpu(meta_data)
        else:
            pending_only = meta_data.get("_pending_gradients_rank") if isinstance(meta_data, dict) else None
            cpu_meta = {"_pending_gradients_rank": _snapshot_to_cpu(pending_only)} if pending_only else {}
        stage_s = time.monotonic() - t0

        payload = {
            "model": cpu_model,
            "optim": cpu_optim,
            "meta": cpu_meta,
        }

        def _worker() -> None:
            try:
                last_exc: BaseException | None = None
                for attempt in range(1, self.max_retries + 1):
                    try:
                        # Pass shallow dict copy so retries still see `_pending_gradients_rank`.
                        meta_copy = dict(payload["meta"]) if isinstance(payload["meta"], dict) else payload["meta"]
                        save_checkpoint(
                            ckpt_dir,
                            step,
                            payload["model"],
                            payload["optim"],
                            meta_copy,
                            rank=self.rank,
                            replicated_optimizer=replicated_optimizer,
                        )
                        if enable_prune and self.world_size > 1:
                            self._write_sentinel(ckpt_dir, step)
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        logger.warning(
                            f"Async checkpoint write failed (rank={self.rank}, step={step}, "
                            f"attempt={attempt}/{self.max_retries}): {exc}"
                        )
                        if attempt < self.max_retries:
                            time.sleep(self.retry_backoff_s * attempt)

                if last_exc is not None:
                    self._last_error = last_exc
                    logger.error(
                        f"Async checkpoint write exhausted retries (rank={self.rank}, step={step}); "
                        f"keeping prior checkpoints intact: {last_exc}"
                    )
                    return

                # Release the large CPU snapshot as soon as this rank's NFS write is committed.
                payload.clear()
                gc.collect()

                if enable_prune and self.rank == 0:
                    all_ok = True if self.world_size <= 1 else self._wait_all_sentinels(ckpt_dir, step)
                    if all_ok:
                        prune_checkpoints(
                            ckpt_dir,
                            current_step=step,
                            milestone_every=milestone_every,
                            optim_anchor_every=optim_anchor_every,
                            rank=0,
                            is_final=is_final,
                        )
                        if self.world_size > 1:
                            self._cleanup_sentinels(ckpt_dir, step)
                    else:
                        logger.error(
                            f"Timed out waiting for all {self.world_size} ranks to commit step {step}; "
                            f"skipping prune to preserve prior checkpoints."
                        )
            except BaseException as exc:
                self._last_error = exc
                logger.error(f"Unexpected error in async checkpoint worker (rank={self.rank}, step={step}): {exc}")
            finally:
                payload.clear()
                gc.collect()

        self._thread = threading.Thread(target=_worker, name=f"async-ckpt-r{self.rank}-s{step}", daemon=False)
        self._thread.start()
        return stage_s


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, replicated_optimizer=False):
    # Full replicas share one optimizer state; legacy checkpoints contain rank shards.
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.pt")
    meta_data = torch.load(meta_path, map_location=device, weights_only=False)
    expected_layout = "replicated" if replicated_optimizer else "sharded"
    if load_optimizer and meta_data.get("optimizer_layout", "sharded") != expected_layout:
        raise ValueError("Optimizer layout differs from the checkpoint; explicit conversion is required")
    optimizer_rank = 0 if replicated_optimizer else rank
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device, weights_only=False)
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{optimizer_rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location="cpu" if replicated_optimizer else device, weights_only=False)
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
