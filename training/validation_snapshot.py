"""A fixed validation token stream, partitioned into unchanged microbatches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.runtime import get_dist_info


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenValidation:
    def __init__(self, directory, B, T, eval_tokens, tokenizer_from):
        self.directory = Path(directory).expanduser().resolve()
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        m = self.manifest
        if m.get("format") != "et_validation_v1":
            raise ValueError("Unsupported validation snapshot format")
        snap_b = int(m["evaluation"]["device_bs"])
        if B < snap_b or B % snap_b != 0:
            raise ValueError(f"Validation snapshot mismatch for device_bs: {snap_b} != {B}")
        expected = dict(max_seq_len=T, eval_tokens=eval_tokens,
                        tokenizer_from=str(tokenizer_from))
        for name, value in expected.items():
            if m["evaluation"][name] != value:
                raise ValueError(f"Validation snapshot mismatch for {name}: {m['evaluation'][name]} != {value}")
        filename = m["tokens"]["file"]
        if Path(filename).name != filename:
            raise ValueError("Validation token file must be inside the snapshot")
        path = self.directory / filename
        if sha256_file(path) != m["tokens"]["sha256"]:
            raise ValueError("Validation token SHA256 mismatch")
        self.tokens = np.load(path, mmap_mode="r", allow_pickle=False)
        self.snap_B, self.B, self.T = snap_b, B, T
        self.pack_factor = B // snap_b
        if B <= 0 or T <= 0 or eval_tokens <= 0 or eval_tokens % (B * T):
            raise ValueError("Validation budget must contain complete microbatches")
        raw_microbatches = eval_tokens // (snap_b * T)
        if self.tokens.shape != (raw_microbatches, snap_b * T + 1) or self.tokens.dtype != np.dtype("<u4"):
            raise ValueError("Invalid validation token shape or dtype")
        if self.tokens.shape[0] != m["tokens"]["microbatches"]:
            raise ValueError("Validation microbatch count mismatch")
        self.microbatches = raw_microbatches // self.pack_factor

    def loader(self, device="cuda", rank=None, world_size=None):
        if rank is None or world_size is None:
            _, rank, _, world_size = get_dist_info()
        if world_size < 1 or not 0 <= rank < world_size or self.microbatches % world_size:
            raise ValueError("Validation microbatches cannot be split evenly between these ranks")
        cuda = torch.device(device).type == "cuda"
        for index in range(rank, self.microbatches, world_size):
            if self.pack_factor == 1:
                # Each row includes the historical +1 target token. Do not concatenate rows.
                scratch = torch.from_numpy(self.tokens[index].astype(np.int64))
                if cuda:
                    scratch = scratch.pin_memory()
                inputs = scratch[:-1].view(self.B, self.T).to(device, non_blocking=cuda)
                targets = scratch[1:].view(self.B, self.T).to(device, non_blocking=cuda)
            else:
                start = index * self.pack_factor
                rows = torch.from_numpy(self.tokens[start : start + self.pack_factor].astype(np.int64))
                if cuda:
                    rows = rows.pin_memory()
                inputs = rows[:, :-1].reshape(self.B, self.T).to(device, non_blocking=cuda)
                targets = rows[:, 1:].reshape(self.B, self.T).to(device, non_blocking=cuda)
            yield inputs, targets
