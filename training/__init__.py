"""Shared training infrastructure: runtime, schedulers, distributed, optimizers, checkpoints."""

from training.checkpointing import find_last_step, load_checkpoint, save_checkpoint
from training.distributed import (
    ReplicatedGradientAccumulator,
    accumulation_steps,
    capture_pending_gradients,
    reduce_gradients,
    restore_pending_gradients,
    synchronize_cutoff_accumulators,
    world_size,
)
from training.optimizers import DistAdam, NorMuon
from training.runtime import (
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_dist_info,
    is_ddp,
    print0,
    replay_yarn_to_final,
    setup_default_logging,
)
from training.schedulers import (
    ForwardScheduleConfig,
    get_bs,
    get_final_ws,
    get_lrm,
    get_muon_momentum,
    get_ws,
)
from training.validation_snapshot import FrozenValidation, sha256_file

__all__ = [
    "DistAdam",
    "ForwardScheduleConfig",
    "FrozenValidation",
    "NorMuon",
    "ReplicatedGradientAccumulator",
    "accumulation_steps",
    "autodetect_device_type",
    "capture_pending_gradients",
    "compute_cleanup",
    "compute_init",
    "find_last_step",
    "get_base_dir",
    "get_bs",
    "get_dist_info",
    "get_final_ws",
    "get_lrm",
    "get_muon_momentum",
    "get_ws",
    "is_ddp",
    "load_checkpoint",
    "print0",
    "reduce_gradients",
    "replay_yarn_to_final",
    "restore_pending_gradients",
    "save_checkpoint",
    "setup_default_logging",
    "sha256_file",
    "synchronize_cutoff_accumulators",
    "world_size",
]
