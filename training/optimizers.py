"""ET optimizers with optional full replicas; CUDA kernels are supplied by the trainer."""
import copy
import os
from collections import defaultdict

import torch
import torch.distributed as dist
from torch import Tensor

compile_dynamic = False

class NorMuon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Warning: This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).

    Differences from standard Muon:
    - Newton-Shulz is replaced with Polar Express for the orthogonalization step
    - NorMuon adds a low-rank variance estimator similar to Adafactor. https://arxiv.org/pdf/2510.05491
    - small 1D parameters handled here instead of in Adam
    - Cautious weight decay, a gated version of decoupled weight decay
    - Custom distributed sizing:
    The model stores all attn and mlp weights in the same shape, and then updates the view as
    needed on the forward pass. This enables attn and mlp weights to be contained within the same
    dist.reduce_scatter_tensor() call. The model architecture has been customized to enable
    (n_attn_layers+n_mlp_layers*2)%8==0 for batching across 8 GPUs with zero padding on mlp and attn.
    The scheduling is:
        1. reduce scatter attn/mlp round 1 (10 attn params 6 mlp params)
        2. reduce scatter attn/mlp round 2 (16 mlp params)
        3. wait on step 1, then compute update of 1 and schedule all gather
        4. wait on step 2, then compute update of 2 and schedule all gather
            GPUs receive [2 ATTN, 2 ATTN, 2 ATTN, 2 ATTN, 2 ATTN, 2 MLP, 2 MLP, 2 MLP]
            GPUs that receive params of type attn reshape before computing update
        5. wait for each all gather to complete and update params
    """
    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, beta2=0.95, custom_sizing=True, *, replicated=False, kernels):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, beta2=beta2)
        self.replicated = replicated
        self.kernels = kernels
        self.world_size = 1 if replicated else (dist.get_world_size() if dist.is_initialized() else 1)
        # custom sizing requires 8 GPUs
        if custom_sizing and self.world_size == 8:
            param_groups = self.generate_custom_param_groups(params)
        else:
            param_groups = self.generate_standard_param_groups(params)
        super().__init__(param_groups, defaults)
        self._wd_scalar_cpu = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._lr_scalar_cpu = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._mom_scalar_cpu = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._beta2_scalar_cpu = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self.should_sync = False
        ddp_overlap_enabled = (
            (not self.replicated)
            and (self.world_size > 1)
            and (os.environ.get("USE_DDP_MUON_OVERLAP", "1") == "1")
        )
        self._use_grad_hooks = ddp_overlap_enabled
        self._stream_all_gather = ddp_overlap_enabled
        self._ag_scratch: dict[tuple, Tensor] = {}
        self._hook_handles = []
        self._hook_pending_counts = [len(g["params"]) for g in self.param_groups]
        self._hook_group_infos = [None for _ in self.param_groups]
        self._hook_ready_order: list[int] = []
        self._ready_order: list[int] = []
        if self._use_grad_hooks:
            self._register_muon_backward_hooks()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Muon stores these buffers in parameter groups, outside Optimizer.state.
        # CPU checkpoint loading avoids keeping two full states on the GPU during warmup.
        for group in self.param_groups:
            device = group["params"][0].device
            for key, val in list(group.items()):
                if isinstance(val, torch.Tensor) and key.startswith(
                    ("momentum_buffer", "second_momentum_buffer", "mantissa")
                ):
                    group[key] = val.to(device=device)

    def reset(self):
        # expose a reset for clearing buffers
        for group in self.param_groups:
            for key, val in group.items():
                if isinstance(val, torch.Tensor) and key.startswith(
                    ("momentum_buffer", "second_momentum_buffer", "mantissa")
                ):
                    val.zero_()

    def generate_standard_param_groups(self, params):
        """
        Use this method if running on less than 8 GPU or experimenting with additional attn or mlp modules.
        Creates one param group per module.
        """
        groups = defaultdict(list)
        for param in params:
            key = (param.label, tuple(param.shape))
            groups[key].append(param)

        param_groups = []
        for (_module_name, _shape), group_params in groups.items():
            # int32-overflow guard: the Muon Triton kernels (XXT / ba_plus_cAA) index the
            # stacked param batch with int32 strides. A single group whose total element
            # count exceeds ~2^31 (e.g. deep macro-block models with many same-shaped expert
            # weights) causes an illegal memory access / NaN. Split oversized groups into
            # chunks that stay safely below the threshold.
            numel = group_params[0].numel() if group_params else 0
            # Guard per-rank chunk elements below 2^30 (int32 Triton strides).
            raw_max = max(1, ((1 << 30) // numel) * self.world_size) if numel else len(group_params)
            if (
                not self.replicated
                and self.world_size > 1
                and os.environ.get("USE_DDP_MUON_OVERLAP", "1") == "1"
            ):
                if group_params and group_params[0].ndim == 3:
                    # 1 3D [E, H, D] tensor per GPU per group: zero idle ranks on 2/4/8 GPUs,
                    # minimal comm buffer, and maximal backward overlap granularity.
                    max_chunk = self.world_size
                else:
                    max_chunk = max(self.world_size, (raw_max // self.world_size) * self.world_size)
            else:
                max_chunk = max(1, (1 << 30) // numel) if numel else len(group_params)
            for i in range(0, len(group_params), max_chunk):
                chunk_params = group_params[i:i + max_chunk]
                chunk_size = (len(chunk_params) + self.world_size - 1) // self.world_size
                param_groups.append(dict(params=chunk_params, chunk_size=chunk_size))

        return param_groups

    def generate_custom_param_groups(self, params):
        """
        Implementation requires that a single GPU does not receive both attn
        and mlp params when a param group is split across GPUs.
        """
        params_list = list(params)
        module_group_order = ['attn', 'mlp']
        group_sizes = [16, 16]  # 10 attn + 6 mlp, then 16 mlp
        params_list.sort(key=lambda x: module_group_order.index(x.label))

        idx = 0
        assert len(params_list) == sum(group_sizes)
        param_groups = []
        for size in group_sizes:
            chunk_size = (size + self.world_size - 1) // self.world_size
            group_params = params_list[idx: idx + size]
            param_groups.append(dict(params=group_params, chunk_size=chunk_size))
            idx += size

        return param_groups

    def step(self):
        self.step_p1()
        self.step_p2()
        self.step_p3()

    def _replicated_update_tensor(
        self,
        group: dict,
        param: Tensor,
        buf_key_suffix: str,
        eff_lr_val: float,
        eff_wd_val: float,
    ) -> None:
        """Zero-copy in-place NorMuon update for a single 3D [E, H, D] parameter tensor."""
        grad = param.grad
        if grad is None:
            return
        m_key = f"momentum_buffer{buf_key_suffix}"
        v_key = f"second_momentum_buffer{buf_key_suffix}"
        man_key = f"mantissa{buf_key_suffix}"

        if m_key not in group:
            group[m_key] = torch.zeros_like(grad, dtype=torch.float32)
        momentum_buffer = group[m_key]
        fused_mom = getattr(self.kernels, "fused_momentum", None)
        if fused_mom is not None:
            self._mom_scalar_cpu.fill_(float(group["momentum"]))
            updated_grads = fused_mom(grad, momentum_buffer, self._mom_scalar_cpu)
        else:
            grad_f = grad.float()
            momentum_buffer.lerp_(grad_f, 1 - group["momentum"])
            updated_grads = grad_f.lerp_(momentum_buffer, group["momentum"])

        grad_shape = updated_grads.shape
        param_shape = param.shape
        if param.label == "attn":
            updated_grads = updated_grads.view(4 * grad_shape[0], grad_shape[1] // 4, grad_shape[2])

        if v_key not in group:
            group[v_key] = (
                torch.zeros_like(updated_grads[..., :, :1], dtype=torch.float32)
                if param_shape[-2] >= param_shape[-1]
                else torch.zeros_like(updated_grads[..., :1, :])
            )
        second_momentum_buffer = group[v_key]

        v_chunk = self.kernels.polar_express(updated_grads, split_baddbmm=(param.label == "mlp"))
        red_dim = -1 if param_shape[-2] >= param_shape[-1] else -2

        if man_key not in group:
            group[man_key] = torch.zeros_like(param, dtype=torch.uint16)
        mantissa = group[man_key]

        self._wd_scalar_cpu.fill_(eff_wd_val)
        self._lr_scalar_cpu.fill_(eff_lr_val)

        fused_vrc = getattr(self.kernels, "fused_var_red_cautious", None)
        self._beta2_scalar_cpu.fill_(float(group["beta2"]))
        if fused_vrc is not None and param.label != "attn":
            fused_vrc(
                param.view(torch.uint16),
                mantissa,
                v_chunk,
                second_momentum_buffer,
                self._beta2_scalar_cpu,
                red_dim,
                self._wd_scalar_cpu,
                self._lr_scalar_cpu,
            )
        else:
            beta2_arg = self._beta2_scalar_cpu if fused_mom is not None else group["beta2"]
            v_chunk = self.kernels.variance_reduction(v_chunk, second_momentum_buffer, beta2_arg, red_dim)
            v_chunk = v_chunk.view(grad_shape)
            batched_fn = getattr(self.kernels, "cautious_update_batched", self.kernels.cautious_update)
            batched_fn(param.view(torch.uint16), mantissa, v_chunk, self._wd_scalar_cpu, self._lr_scalar_cpu)

    def _launch_group_reduce_scatter(self, group: dict) -> dict:
        params: list[Tensor] = group["params"]
        chunk_size = group["chunk_size"]
        padded_num_params = chunk_size * self.world_size

        stacked_grads = torch.empty(
            (padded_num_params, *params[0].shape),
            dtype=params[0].dtype,
            device=params[0].device,
        )
        for i, p in enumerate(params):
            if p.grad is not None:
                stacked_grads[i].copy_(p.grad, non_blocking=True)
            else:
                stacked_grads[i].zero_()
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()

        grad_chunk = torch.empty_like(stacked_grads[:chunk_size])
        reduce_future = dist.reduce_scatter_tensor(
            grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True
        )
        return dict(
            grad_chunk=grad_chunk,
            stacked_grads=stacked_grads,
            reduce_future=reduce_future,
        )

    def _register_muon_backward_hooks(self) -> None:
        # Only hook strictly sequentially-layered 3D MoE groups (95% of 8B params).
        # Because transformer layers execute backward in strict reverse topological order (L -> L-1),
        # every rank is guaranteed to enqueue NCCL reduce_scatter collectives in identical order (deadlock-free).
        for g_idx, group in enumerate(self.param_groups):
            params = group["params"]
            if not params or params[0].ndim != 3:
                continue
            for p in params:
                def _make_hook(idx: int):
                    @torch.no_grad()
                    def _hook(_param):
                        if not self.should_sync:
                            return
                        rem = self._hook_pending_counts[idx] - 1
                        self._hook_pending_counts[idx] = rem
                        if rem == 0 and self._hook_group_infos[idx] is None:
                            self._hook_group_infos[idx] = self._launch_group_reduce_scatter(
                                self.param_groups[idx]
                            )
                            self._hook_ready_order.append(idx)
                    return _hook
                self._hook_handles.append(p.register_post_accumulate_grad_hook(_make_hook(g_idx)))

    @torch.no_grad()
    def step_p1(self):
        """Part 1: Launch distributed reduce_scatter operations for parameter groups."""
        self.group_infos = [None for _ in self.param_groups]
        self._ready_order = []
        if self.replicated:
            return

        # Consume any groups already launched during backward via hooks (preserving earliest-first order).
        for g_idx in self._hook_ready_order:
            info = self._hook_group_infos[g_idx]
            if info is not None:
                self.group_infos[g_idx] = info
                self._ready_order.append(g_idx)

        # Fallback: launch any remaining groups not fired by hooks.
        for g_idx, group in enumerate(self.param_groups):
            params: list[Tensor] = group["params"]
            if not params:
                continue
            if self.group_infos[g_idx] is None:
                self.group_infos[g_idx] = self._launch_group_reduce_scatter(group)
                self._ready_order.append(g_idx)

        # Reset hook state for next step.
        for g_idx, group in enumerate(self.param_groups):
            self._hook_pending_counts[g_idx] = len(group["params"])
            self._hook_group_infos[g_idx] = None
        self._hook_ready_order.clear()
        self.should_sync = False

    @torch.no_grad()
    def step_p2(self):
        """Part 2: Compute gradient updates and launch all_gather operations."""
        rank = 0 if self.replicated else dist.get_rank()
        group_infos = self.group_infos
        self.all_gather_infos = []

        iter_indices = (
            self._ready_order
            if (not self.replicated and self._ready_order)
            else list(range(len(self.param_groups)))
        )
        prev_ag = None
        for g_idx in iter_indices:
            group = self.param_groups[g_idx]
            info = group_infos[g_idx]
            params = group["params"]
            if not params:
                continue

            if "param_lr_cpu" not in group:
                lr_mults = []
                wd_mults = []
                for p in params:
                    shape = p.shape
                    if len(shape) >= 2:
                        # NOTE: intentional (matches 1b-100b & 8b-100b) — shape_mult uses un-split
                        # (4*dim, dim) qkvo_w so attention matrices receive 2x LR and 2x WD.
                        shape_mult = max(1.0, shape[-2] / shape[-1]) ** 0.5
                    else:
                        shape_mult = 1.0
                    lr_mults.append(shape_mult * getattr(p, "lr_mul", 1.0))
                    wd_mults.append(getattr(p, "wd_mul", 1.0))
                group["param_lr_cpu"] = torch.tensor(lr_mults, dtype=torch.float32, device="cpu")
                group["param_wd_cpu"] = torch.tensor(wd_mults, dtype=torch.float32, device="cpu")

            eff_lr_all = group["param_lr_cpu"] * group["lr"]
            eff_wd_all = group["param_wd_cpu"] * group["weight_decay"] * group["lr"]

            # Fast zero-copy replicated path for native 3D batched params [E, H, D].
            if self.replicated and params[0].ndim == 3:
                for p_idx, p in enumerate(params):
                    self._replicated_update_tensor(
                        group,
                        p,
                        buf_key_suffix=f"_{p_idx}",
                        eff_lr_val=float(eff_lr_all[p_idx].item()),
                        eff_wd_val=float(eff_wd_all[p_idx].item()),
                    )
                continue

            if self.replicated:
                num_params = len(params)
                module_idx = 0
                grad_chunk = torch.stack([p.grad for p in params], dim=0)
            else:
                if info["reduce_future"] is not None:
                    info["reduce_future"].wait()
                info["stacked_grads"] = None
                grad_chunk = info["grad_chunk"]
                info["grad_chunk"] = None
                chunk_size = group["chunk_size"]
                start_idx = rank * chunk_size
                module_idx = start_idx if start_idx < len(params) else 0
                num_params = min(chunk_size, max(0, len(params) - start_idx))

            is_3d = params[0].ndim == 3
            if "momentum_buffer" not in group:
                group["momentum_buffer"] = torch.zeros_like(grad_chunk[:num_params], dtype=torch.float32)

            momentum_buffer = group["momentum_buffer"]
            fused_mom = getattr(self.kernels, "fused_momentum", None)
            if fused_mom is not None and num_params > 0:
                self._mom_scalar_cpu.fill_(float(group["momentum"]))
                updated_grads = fused_mom(grad_chunk[:num_params], momentum_buffer, self._mom_scalar_cpu)
            else:
                grad_f = grad_chunk[:num_params].float()
                momentum_buffer.lerp_(grad_f, 1 - group["momentum"])
                updated_grads = grad_f.lerp_(momentum_buffer, group["momentum"])

            grad_shape = updated_grads.shape
            ref_param = params[module_idx]
            param_shape = ref_param.shape
            if ref_param.label == "attn":
                for p in params[module_idx:module_idx + num_params]:
                    assert p.label == "attn"
                updated_grads = updated_grads.view(4 * grad_shape[0], grad_shape[1] // 4, grad_shape[2])
            elif is_3d:
                updated_grads = updated_grads.view(-1, grad_shape[-2], grad_shape[-1])

            if "second_momentum_buffer" not in group:
                group["second_momentum_buffer"] = (
                    torch.zeros_like(updated_grads[..., :, :1], dtype=torch.float32)
                    if param_shape[-2] >= param_shape[-1]
                    else torch.zeros_like(updated_grads[..., :1, :])
                )
            second_momentum_buffer = group["second_momentum_buffer"]

            eff_lr_cpu = eff_lr_all[module_idx:module_idx + num_params]
            eff_wd_cpu = eff_wd_all[module_idx:module_idx + num_params]

            if num_params == 0:
                v_chunk = updated_grads
            else:
                v_chunk = self.kernels.polar_express(updated_grads, split_baddbmm=(ref_param.label == "mlp"))

            red_dim = -1 if param_shape[-2] >= param_shape[-1] else -2

            in_place_single = (not self.replicated) and (num_params == 1) and (params[module_idx].is_contiguous())
            if num_params > 0:
                if in_place_single:
                    param_chunk = params[module_idx].unsqueeze(0)
                else:
                    param_chunk = torch.stack(params[module_idx:module_idx + num_params])
                if "mantissa" not in group:
                    group["mantissa"] = torch.zeros_like(param_chunk, dtype=torch.uint16)
                mantissa = group["mantissa"]

                uniform_lr_wd = num_params == 1 or (
                    bool((eff_lr_cpu == eff_lr_cpu[0]).all().item())
                    and bool((eff_wd_cpu == eff_wd_cpu[0]).all().item())
                )
                fused_vrc = getattr(self.kernels, "fused_var_red_cautious", None)
                self._beta2_scalar_cpu.fill_(float(group["beta2"]))
                if uniform_lr_wd and fused_vrc is not None and ref_param.label != "attn":
                    self._wd_scalar_cpu.fill_(float(eff_wd_cpu[0].item()))
                    self._lr_scalar_cpu.fill_(float(eff_lr_cpu[0].item()))
                    fused_vrc(
                        param_chunk.view(-1, param_shape[-2], param_shape[-1]).view(torch.uint16),
                        mantissa.view(-1, param_shape[-2], param_shape[-1]),
                        v_chunk,
                        second_momentum_buffer,
                        self._beta2_scalar_cpu,
                        red_dim,
                        self._wd_scalar_cpu,
                        self._lr_scalar_cpu,
                    )
                else:
                    beta2_arg = self._beta2_scalar_cpu if fused_mom is not None else group["beta2"]
                    v_chunk = self.kernels.variance_reduction(
                        v_chunk, second_momentum_buffer, beta2_arg, red_dim
                    )
                    v_chunk = v_chunk.view(grad_shape)
                    batched_fn = getattr(self.kernels, "cautious_update_batched", None)
                    if uniform_lr_wd and batched_fn is not None:
                        self._wd_scalar_cpu.fill_(float(eff_wd_cpu[0].item()))
                        self._lr_scalar_cpu.fill_(float(eff_lr_cpu[0].item()))
                        batched_fn(
                            param_chunk.view(torch.uint16),
                            mantissa,
                            v_chunk,
                            self._wd_scalar_cpu,
                            self._lr_scalar_cpu,
                        )
                    else:
                        for local_idx in range(num_params):
                            self.kernels.cautious_update(
                                param_chunk[local_idx].view(torch.uint16),
                                mantissa[local_idx],
                                v_chunk[local_idx],
                                eff_wd_cpu[local_idx],
                                eff_lr_cpu[local_idx],
                            )
            else:
                self._beta2_scalar_cpu.fill_(float(group["beta2"]))
                beta2_arg = self._beta2_scalar_cpu if fused_mom is not None else group["beta2"]
                v_chunk = self.kernels.variance_reduction(
                    v_chunk, second_momentum_buffer, beta2_arg, red_dim
                )
                param_chunk = torch.zeros_like(v_chunk.view(grad_shape), dtype=torch.bfloat16)

            if self.replicated:
                for i, p in enumerate(params):
                    p.copy_(param_chunk[i], non_blocking=True)
                continue

            chunk_size = group["chunk_size"]
            padded_num_params = chunk_size * self.world_size
            if num_params == chunk_size and param_chunk.dtype == torch.bfloat16 and param_chunk.is_contiguous():
                updated_params = param_chunk
            else:
                updated_params = torch.empty_like(grad_chunk, dtype=torch.bfloat16)
                updated_params[:num_params].copy_(param_chunk)
                if num_params < chunk_size:
                    updated_params[num_params:].zero_()

            if self._stream_all_gather and prev_ag is not None:
                # Previous group's all_gather overlapped with this groups PolarExpress;
                # drain before reusing the scratch buffer (caps peak HBM to 1 group).
                if prev_ag["gather_future"] is not None:
                    prev_ag["gather_future"].wait()
                prev_unstacked = torch.unbind(prev_ag["stacked_params"])
                skip_i = prev_ag["skip_idx"]
                for i, p in enumerate(prev_ag["orig_params"]):
                    if i != skip_i:
                        p.copy_(prev_unstacked[i], non_blocking=True)
                prev_ag = None

            if self._stream_all_gather:
                ag_key = (padded_num_params, tuple(param_shape), updated_params.dtype, updated_params.device)
                stacked_params = self._ag_scratch.get(ag_key)
                if stacked_params is None:
                    stacked_params = torch.empty(
                        (padded_num_params, *param_shape),
                        dtype=updated_params.dtype,
                        device=updated_params.device,
                    )
                    self._ag_scratch[ag_key] = stacked_params
            else:
                stacked_params = torch.empty(
                    (padded_num_params, *param_shape),
                    dtype=updated_params.dtype,
                    device=updated_params.device,
                )
            gather_future = dist.all_gather_into_tensor(
                stacked_params, updated_params, async_op=True
            )

            ag_entry = {
                "gather_future": gather_future,
                "stacked_params": stacked_params,
                "updated_params": updated_params,
                "orig_params": params,
                "skip_idx": module_idx if in_place_single else -1,
            }
            if self._stream_all_gather:
                prev_ag = ag_entry
            else:
                self.all_gather_infos.append(ag_entry)

        if self._stream_all_gather:
            if prev_ag is not None:
                self.all_gather_infos.append(prev_ag)
        else:
            for info in self.all_gather_infos[:-1]:
                if info["gather_future"] is not None:
                    info["gather_future"].wait()
                stacked_params = info["stacked_params"]
                orig_params = info["orig_params"]
                unstacked_params = torch.unbind(stacked_params)
                for i, p in enumerate(orig_params):
                    p.copy_(unstacked_params[i], non_blocking=True)

    @torch.no_grad()
    def step_p3(self):
        """Part 3: Wait for final all gather to complete and copy results back into original parameter tensors."""
        if not self.all_gather_infos:
            return
        info = self.all_gather_infos[-1]
        if info["gather_future"] is not None:
            info["gather_future"].wait()
        stacked_params = info["stacked_params"]
        orig_params = info["orig_params"]
        unstacked_params = torch.unbind(stacked_params)
        skip_i = info.get("skip_idx", -1)
        for i, p in enumerate(orig_params):
            if i != skip_i:
                p.copy_(unstacked_params[i], non_blocking=True)

class DistAdam(torch.optim.Optimizer):
    def __init__(self, params, label_order: list[str], betas: list[list[float]], lr: float = 1e-3, eps: float = 1e-8, weight_decay: float = 0.01, *, replicated=False):
        self.replicated = replicated
        self.world_size = 1 if replicated else (dist.get_world_size() if dist.is_initialized() else 1)
        defaults = dict(lr=lr, eps=eps, weight_decay=weight_decay)
        params = list(params)
        self.params = params
        # Group by label, with explicit ordering for execution control.
        params_by_label = defaultdict(list)
        for p in params:
            params_by_label[getattr(p, 'label', None)].append(p)
        param_groups = []
        for idx, label in enumerate(label_order):
            if label in params_by_label:
                param_groups.append(dict(params=params_by_label[label], betas=betas[idx]))
        # include any unlabeled params at the end (processed last)
        if None in params_by_label:
            param_groups.append(dict(params=params_by_label[None]))
        super().__init__(param_groups, defaults)
        # init state: small or non-divisible params use full-sized replicated state, others use sharded
        for p in params:
            chunk = p if self._is_replicated_param(p) else p[:p.size(0) // self.world_size]
            exp_avg = torch.zeros_like(chunk, dtype=torch.float32, device=p.device)
            self.state[p] = dict(step=0, exp_avg=exp_avg, exp_avg_sq=torch.zeros_like(exp_avg))

        # tag the final param for optimizer pipelining, run all gather after muon copy
        #param_groups[-1]['params'][-1].is_final_param = True
        if len(param_groups) > 0 and len(param_groups[-1]['params']) > 0:
            param_groups[-1]['params'][-1].is_final_param = True

        # DistributedAdam implementation by @vagrawal, @akash5474
        self.should_sync = False
        self._reduce_scatter_hooks = []
        self._reduce_scatter_futures = {}
        # 0-D CPU tensors to avoid recompilation in _update_step
        self._step_size_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._eff_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        if not self.replicated:
            self.register_backward_hooks()

    def _is_replicated_param(self, param: torch.Tensor) -> bool:
        return (
            self.replicated
            or param.numel() < 1024
            or param.ndim == 0
            or (param.shape[0] % self.world_size != 0)
        )

    def register_backward_hooks(self):
        for group in self.param_groups:
            for param in group["params"]:
                self._reduce_scatter_hooks.append(param.register_post_accumulate_grad_hook(self._sync_gradient))

    def load_state_dict(self, state_dict):
        """Override to preserve exact float32 optimizer moments without bfloat16 truncation."""
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])

        param_to_saved_state = {}
        for local_group, saved_group in zip(self.param_groups, saved_groups):
            for param, saved_id in zip(local_group["params"], saved_group["params"]):
                if saved_id in saved_state:
                    param_to_saved_state[param] = saved_state[saved_id]

        super().load_state_dict(state_dict)

        for param, src in param_to_saved_state.items():
            dst = self.state[param]
            for key, value in src.items():
                if isinstance(value, torch.Tensor):
                    dst[key] = value.detach().to(device=param.device, dtype=value.dtype).clone()
                else:
                    dst[key] = copy.deepcopy(value)

    @torch.no_grad()
    def _sync_gradient(self, param):
        if not self.should_sync:
            return

        grad = param.grad
        if self._is_replicated_param(param):
            # Small or non-divisible params: use all_reduce (no scatter/gather needed)
            self._reduce_scatter_futures[param] = (
                dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future(),
                grad
            )
        else:
            rank_size = grad.shape[0] // self.world_size
            if grad is not None:
                grad_slice = torch.empty_like(grad[:rank_size])
                self._reduce_scatter_futures[param] = (
                    dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future(),
                    grad_slice
                )

    def wait_for_gradients(self):
        """Wait for all in-flight gradient collectives launched during backward."""
        for fut, _ in self._reduce_scatter_futures.values():
            fut.wait()

    def copy_lm_to_embed(self):
        # Prefer saved explicit refs
        lm_head = getattr(self, "_lm_head_param", None)
        embed = getattr(self, "_embed_param", None)

        # if not found, try find by label in param_groups
        if lm_head is None or embed is None:
            for g in self.param_groups:
                for p in g["params"]:
                    lbl = getattr(p, "label", None)
                    if lbl == "lm_head":
                        lm_head = p
                    elif lbl == "embed":
                        embed = p

        # fallback: if you have name map saved in optimizer (recommended), use it
        if (lm_head is None or embed is None) and getattr(self, "_named_params", None):
            for name, p in self.params:
                if lm_head is None and ("lm_head" in name and p.dim() == 2):
                    lm_head = p
                if embed is None and ("embed" in name and p.dim() == 2):
                    embed = p

        # final fallback: match by identical shape among 2D big tensors
        if lm_head is None or embed is None:
            cand = [p for g in self.param_groups for p in g["params"] if p.dim() == 2]
            # try to find two tensors with same shape and large vocab dim
            for a in cand:
                for b in cand:
                    if a is b:
                        continue
                    if tuple(a.shape) == tuple(b.shape) and a.shape[0] > 10000:
                        lm_head = a
                        embed = b
                        break
                if lm_head is not None:
                    break

        if lm_head is None or embed is None:
            #print("copy_lm_to_embed: failed to locate lm_head/embed; skipping copy")
            return

        # safety: ensure shapes match
        if tuple(lm_head.shape) != tuple(embed.shape):
            raise RuntimeError(f"copy_lm_to_embed: shape mismatch embed {tuple(embed.shape)} vs lm_head {tuple(lm_head.shape)}")

        # cast if necessary and copy
        embed.data.copy_(lm_head.data.to(embed.dtype))
        #print("copy_lm_to_embed: success")


    @staticmethod
    @torch.compile(dynamic=compile_dynamic, fullgraph=True)
    def _update_step(p_slice, g_slice, exp_avg, exp_avg_sq, beta1, beta2, eps, step_size_t, eff_wd_t):
        """Compiled Adam update step. step_size_t and eff_wd_t are 0-D CPU tensors to avoid recompilation."""
        exp_avg.mul_(beta1).add_(g_slice, alpha=1 - beta1)  # exp_avg = beta1 * exp_avg + (1 - beta1) * g_slice
        exp_avg_sq.mul_(beta2).addcmul_(g_slice, g_slice, value=1 - beta2)  # exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * g_slice^2
        # compute step
        update = exp_avg.div(exp_avg_sq.sqrt().add_(eps)).mul_(step_size_t)  # update = (exp_avg / (sqrt(exp_avg_sq) + eps)) * step_size
        # cautious weight decay
        mask = (update * p_slice) > 0
        update.addcmul_(p_slice, mask, value=eff_wd_t)  # update += eff_wd_t * p_slice * mask
        p_slice.add_(other=update, alpha=-1.0)  # p_slice -= update

    @torch.no_grad()
    def step(self, muon_opt):
        muon_opt.step_p1()
        rank = 0 if self.replicated else dist.get_rank()
        all_gather_futures: list[torch.Future] = []

        last_param = None
        last_p_slice = None
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']
            for param in group['params']:
                if self.replicated:
                    if param.grad is None:
                        continue
                    g_slice = param.grad
                else:
                    if param not in self._reduce_scatter_futures:
                        continue
                    fut, g_slice = self._reduce_scatter_futures[param]
                    fut.wait()

                is_small = self._is_replicated_param(param)
                if is_small:
                    # Small params: g_slice is actually full grad, p_slice is full param
                    p_slice = param
                else:
                    rank_size = param.shape[0] // self.world_size
                    p_slice = param[rank * rank_size:(rank + 1) * rank_size]

                lr = group['lr'] * getattr(param, "lr_mul", 1.0)
                state = self.state[param]
                state["step"] += 1
                t = state["step"]

                # Pre-compute changing values as 0-D CPU tensors to avoid recompilation.
                # `.fill_(value)` is the same as "= value", but doesn't change the tensor object.
                bias1, bias2 = 1 - beta1 ** t, 1 - beta2 ** t
                self._step_size_t.fill_(lr * (bias2 ** 0.5 / bias1))
                self._eff_wd_t.fill_(lr * lr * wd * getattr(param, "wd_mul", 1.0)) # `lr` included twice to serve as weight decay schedule.

                DistAdam._update_step(p_slice, g_slice, state["exp_avg"], state["exp_avg_sq"],
                                      beta1, beta2, eps, self._step_size_t, self._eff_wd_t)

                if not is_small:
                    if getattr(param, "is_final_param", False):
                        last_param = param
                        last_p_slice = p_slice
                    else:
                        all_gather_futures.append(dist.all_gather_into_tensor(param, p_slice, async_op=True).get_future())
        self._reduce_scatter_futures.clear()

        muon_opt.step_p2()
        # дождёмся всех обычных all_gather futures (если есть)
        if all_gather_futures:
            torch.futures.collect_all(all_gather_futures).wait()

        # обработаем последний параметр отдельно
        if last_param is not None:
            last_all_gather_future = dist.all_gather_into_tensor(last_param, last_p_slice, async_op=True).get_future()
            muon_opt.step_p3()
            torch.futures.collect_all([last_all_gather_future]).wait()
        else:
            # нет last_param — просто выполним шаг p3
            muon_opt.step_p3()

