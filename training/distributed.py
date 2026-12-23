"""Collectives shared by CUDA training and CPU/Gloo equivalence checks."""
import os

import torch
import torch.distributed as dist


def world_size():
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def accumulation_steps(total_tokens, microbatch_size, sequence_length, replicas):
    divisor = microbatch_size * sequence_length * replicas
    if min(total_tokens, microbatch_size, sequence_length, replicas) <= 0 or total_tokens % divisor:
        raise ValueError("Global token batch must be a positive multiple of microbatch_size * sequence_length * WORLD_SIZE")
    return total_tokens // divisor


@torch.no_grad()
def reduce_gradients(parameters, bucket_bytes=64 * 1024 * 1024, *, average=False):
    """Reduce full gradients once, before clipping and the local optimizer step.

    Missing local gradients count as zero; globally unused parameters stay unused.
    BF16/FP16 communication uses FP32. Buckets cap temporary communication memory.
    """
    replicas = world_size()
    params = list(parameters)
    if replicas == 1 or not params:
        return
    present = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    groups = {}
    for p, used in zip(params, present.tolist()):
        if not used:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if p.grad.is_sparse:
            raise ValueError("Replicated ET optimizers require dense gradients")
        p.grad = p.grad.contiguous()
        dtype = torch.float64 if p.grad.dtype == torch.float64 else torch.float32
        groups.setdefault((p.device, dtype), []).append(p.grad.view(-1))
    use_async = os.environ.get("USE_DDP_ASYNC_REPL", "1") == "1"
    for (device, dtype), grads in groups.items():
        eff_bucket_bytes = max(bucket_bytes, 256 * 1024 * 1024) if (use_async and device.type == "cuda") else bucket_bytes
        capacity = max(1, eff_bucket_bytes // torch.empty((), dtype=dtype).element_size())
        views, filled = [], 0
        inflight = None

        def drain():
            nonlocal inflight
            if inflight is None:
                return
            work, packed, prev_views = inflight
            work.wait()
            if average:
                packed.div_(replicas)
            offset = 0
            for view in prev_views:
                view.copy_(packed[offset:offset + view.numel()])
                offset += view.numel()
            inflight = None

        def flush():
            nonlocal inflight
            packed = torch.cat([v.to(dtype=dtype) for v in views])
            if use_async:
                drain()
                work = dist.all_reduce(packed, op=dist.ReduceOp.SUM, async_op=True)
                inflight = (work, packed, list(views))
            else:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
                if average:
                    packed.div_(replicas)
                offset = 0
                for view in views:
                    view.copy_(packed[offset:offset + view.numel()])
                    offset += view.numel()

        for grad in grads:
            offset = 0
            while offset < grad.numel():
                count = min(capacity - filled, grad.numel() - offset)
                views.append(grad[offset:offset + count])
                offset += count
                filled += count
                if filled == capacity:
                    flush()
                    views, filled = [], 0
        if views:
            flush()
        drain()


@torch.no_grad()
def synchronize_cutoff_accumulators(layers):
    """Merge sums AND counts in a single packed all_reduce before applying EMA."""
    layers = list(layers)
    if world_size() == 1 or not layers:
        return
    lengths = [layer.cutoff_accum_sum.numel() for layer in layers]
    total_sums = sum(lengths)
    packed = torch.cat(
        [layer.cutoff_accum_sum.reshape(-1).to(torch.float64) for layer in layers]
        + [layer.cutoff_accum_count.reshape(-1).to(torch.float64) for layer in layers]
    )
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    sums = packed[:total_sums]
    counts = packed[total_sums:]
    for layer, values, count in zip(layers, sums.split(lengths), counts):
        layer.cutoff_accum_sum.copy_(values.to(layer.cutoff_accum_sum.dtype).view_as(layer.cutoff_accum_sum))
        layer.cutoff_accum_count.copy_(count.round().to(layer.cutoff_accum_count.dtype))


def capture_pending_gradients(model):
    """Preserve Adam's unstepped gradients in an even-step checkpoint."""
    return {name: param.grad.detach() for name, param in model.named_parameters() if param.grad is not None}


def restore_pending_gradients(model, pending):
    for name, param in model.named_parameters():
        param.grad = pending[name].to(device=param.device, dtype=param.dtype).clone() if name in pending else None


class ReplicatedGradientAccumulator:
    """Keep each microbatch backward scaled exactly as in the single-GPU run.

    Loss is divided by GLOBAL microbatches per step, then new gradients are SUMmed.
    Adam's already-global carry from an even step must not be SUMmed a second time.
    On one process the historical accumulation order is left unchanged.
    """
    def __init__(self, parameters):
        self.params = list(parameters)
        self.pending = None

    def begin(self):
        if world_size() == 1:
            return
        if self.pending is not None:
            raise RuntimeError("Gradient accumulation already active")
        self.pending = {p: p.grad for p in self.params if p.grad is not None}
        for p in self.params:
            p.grad = None

    def finish(self):
        if world_size() == 1:
            return
        if self.pending is None:
            raise RuntimeError("Call begin() before gradient accumulation")
        reduce_gradients(self.params)
        for p, previous in self.pending.items():
            if p.grad is None:
                p.grad = previous
            else:
                p.grad.add_(previous)
        self.pending = None
