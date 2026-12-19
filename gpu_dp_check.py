"""Проверка полной модели на GPU: реальные optimizers, FP8, NCCL и фиксированный val."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from training.schedulers import get_lrm
from training.validation_snapshot import FrozenValidation


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def elapsed_max(start, device):
    torch.cuda.synchronize(device)
    value = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def cpu_copy(values):
    return {name: value.detach().cpu().clone() if value.device.type == "cpu" else value.detach().cpu()
            for name, value in values.items()}


def save_tensors(path, values):
    tmp = path.with_suffix(".pending.pt")
    data = cpu_copy(values)
    torch.save(data, tmp)
    del data
    os.replace(tmp, path)
    print("SNAPSHOT", path.name, path.stat().st_size, flush=True)


def tensor_metrics(actual, expected):
    """Compare every element; chunking bounds temporary GPU memory."""
    missing = sorted(set(actual) ^ set(expected))
    if missing:
        raise AssertionError(f"Tensor keys differ: {missing[:20]}")
    rows, names = [], []
    for name, value in actual.items():
        other = expected[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise AssertionError((name, value.shape, other.shape, value.dtype, other.dtype))
        flat = value.detach().reshape(-1)
        ref = other.reshape(-1)
        total = torch.zeros(7, device=value.device, dtype=torch.float64)
        max_abs = torch.zeros((), device=value.device)
        for offset in range(0, flat.numel(), 4 * 1024 * 1024):
            a = flat[offset:offset+4*1024*1024].float()
            b = ref[offset:offset+4*1024*1024].to(device=value.device).float()
            delta = a - b
            part = torch.stack((delta.square().sum(), b.square().sum(), a.square().sum(),
                                (a*b).sum(), (a != b).sum().float(),
                                (~torch.isfinite(a)).sum().float(), (~torch.isfinite(b)).sum().float()))
            total.add_(part.double())
            max_abs = torch.maximum(max_abs, delta.abs().max())
        rows.append(torch.cat((total, max_abs.double().reshape(1))))
        names.append(name)
    if not rows:
        return dict(exact=True, elements=0, relative_l2=0.0, max_abs=0.0)
    stats = torch.stack(rows).cpu().tolist()
    nonfinite = sum(s[5] + s[6] for s in stats)
    if nonfinite:
        raise AssertionError(f"Non-finite tensor values: {nonfinite}")
    diff = sum(s[0] for s in stats); refnorm = sum(s[1] for s in stats)
    actualnorm = sum(s[2] for s in stats); dot = sum(s[3] for s in stats)
    per_tensor = [dict(name=n, relative_l2=math.sqrt(s[0]/max(s[1], 1e-30)),
                       max_abs=s[7], reference_l2=math.sqrt(s[1]), different_elements=int(s[4]))
                  for n, s in zip(names, stats)]
    return dict(exact=all(s[4] == 0 for s in stats),
                elements=sum(v.numel() for v in actual.values()),
                different_elements=int(sum(s[4] for s in stats)),
                relative_l2=math.sqrt(diff/max(refnorm, 1e-30)),
                reference_l2=math.sqrt(refnorm), actual_l2=math.sqrt(actualnorm),
                cosine=dot/math.sqrt(max(refnorm*actualnorm, 1e-60)),
                max_abs=max(s[7] for s in stats),
                largest_absolute_errors=sorted(per_tensor, key=lambda x:x["max_abs"], reverse=True)[:12])


def compare_file(path, values):
    baseline = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    report = tensor_metrics(values, baseline)
    del baseline
    gc.collect()
    return report


def replica_metrics(values, device, world):
    if world == 1:
        return dict(exact=True, different_elements=0, max_abs=0.0)
    count = torch.zeros((), device=device, dtype=torch.float64)
    maximum = torch.zeros((), device=device)
    details, names = [], []
    for name, value in values.items():
        local_count = torch.zeros((), device=device, dtype=torch.float64)
        local_maximum = torch.zeros((), device=device)
        flat = value.detach().reshape(-1)
        for offset in range(0, flat.numel(), 4*1024*1024):
            view = flat[offset:offset+4*1024*1024]
            actual = view.to(torch.int32) if view.dtype == torch.uint16 else view
            reference = actual.clone()
            dist.broadcast(reference, src=0)
            local_count.add_((actual != reference).sum())
            local_maximum = torch.maximum(local_maximum, (view.float()-reference.float()).abs().max())
        count.add_(local_count)
        maximum = torch.maximum(maximum, local_maximum)
        details.append(torch.stack((local_count, local_maximum.double())))
        names.append(name)
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    differences = []
    if details:
        packed = torch.stack(details)
        dist.all_reduce(packed, op=dist.ReduceOp.MAX)
        differences = [dict(name=name, different_elements=int(stats[0]), max_abs=stats[1])
                       for name, stats in zip(names, packed.cpu().tolist()) if stats[0] != 0]
    return dict(exact=count.item()==0, different_elements=int(count.item()), max_abs=maximum.item(),
                different_tensors=differences[:40])


def optimizer_values(model, manager):
    values = {}
    for name, param in model.named_parameters():
        for key, value in manager.adam_opt.state.get(param, {}).items():
            if isinstance(value, torch.Tensor): values[f"adam.{name}.{key}"] = value
    for index, group in enumerate(manager.muon_opt.param_groups):
        for key in ("momentum_buffer", "second_momentum_buffer", "mantissa"):
            if key in group: values[f"muon.group{index}.{key}"] = group[key]
    return values


def cutoff_values(model):
    return {name: value for name, value in model.named_buffers()
            if "cutoff_ema" in name}


def run_gpu_check(model, manager, main_args, args, device, rank, world):
    assert (os.getuid(), os.getgid()) == (1003, 1004)
    config_path = Path(main_args.gpu_check).resolve()
    cfg = json.loads(config_path.read_text())
    mode = cfg["mode"]
    if mode == "train_smoke":
        from gpu_train_smoke import run_train_smoke
        return run_train_smoke(model, manager, main_args, args, device, rank, world, cfg)
    assert mode in {"reference", "candidate", "speed"}
    assert world in {1, 4}
    if mode == "reference": assert world == 1
    output = Path(cfg["output"]).resolve()
    reference = Path(cfg.get("reference", cfg["output"])).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "complete.json").exists():
            raise FileExistsError(output / "complete.json")
    dist.barrier()
    local_microbatches = main_args.total_batch_size // (main_args.device_bs * main_args.max_seq_len * world)
    global_microbatches = local_microbatches * world
    assert global_microbatches == 16 and main_args.optimizer_layout == "replicated"
    assert main_args.data_layout == "global_microbatches" and main_args.et_sync_cutoff_state
    assert not os.environ.get("DISABLE_FP8")
    snapshot = FrozenValidation(main_args.val_snapshot, main_args.device_bs, main_args.max_seq_len,
                                main_args.eval_tokens, main_args.tokenizer_from)
    batches = list(snapshot.loader(device, rank=rank, world_size=world))
    torch.cuda.synchronize(device)
    cumulative = torch.arange(0, main_args.device_bs*main_args.max_seq_len+1,
                              main_args.max_seq_len, device=device, dtype=torch.int32)
    reference_records = {}
    if mode == "candidate":
        saved = json.loads((reference / "complete.json").read_text())
        assert saved["validation_sha256"] == snapshot.manifest["tokens"]["sha256"]
        assert saved["seed"] == main_args.seed
        reference_records = {row["step"]:row for row in saved["records"]}
    report = dict(mode=mode, world_size=world, pid=os.getpid(), uid=os.getuid(),
                  seed=main_args.seed, parameter_count=sum(p.numel() for p in model.parameters()),
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  device_name=torch.cuda.get_device_name(device),
                  total_batch_size=main_args.total_batch_size, device_bs=main_args.device_bs,
                  sequence_length=main_args.max_seq_len,
                  local_microbatches=local_microbatches, backward_divisor=global_microbatches,
                  validation_sha256=snapshot.manifest["tokens"]["sha256"],
                  compile_scope=os.environ.get("TORCH_COMPILE_SCOPE"),
                  fp8_enabled=True, records=[],
                  comparison_scope="Последовательные обновления из одинаковой инициализации; выборочные позиции исторического расписания, без воспроизведения 195000 шагов.")
    if rank == 0:
        print("GPU_CHECK_START", json.dumps({k:v for k,v in report.items() if k!='records'}, ensure_ascii=False), flush=True)
        if mode == "reference": save_tensors(output / "initial.pt", model.state_dict())
        elif mode == "candidate":
            report["initial_parameters"] = compare_file(reference / "initial.pt", model.state_dict())
            assert report["initial_parameters"]["exact"], report["initial_parameters"]
            print("INITIAL_PARAMETERS_EXACT", flush=True)
        write_json(output / "progress.json", report)
    dist.barrier()
    steps = cfg["steps"]
    capture = set(cfg.get("capture_steps", []))
    warmups = set(cfg.get("warmup_steps", []))
    model.train()
    forward_samples = []
    sampled_positions = [batch * main_args.max_seq_len + offset
                         for batch in range(main_args.device_bs)
                         for offset in (0, main_args.max_seq_len // 2, main_args.max_seq_len - 1)]
    sample_index = torch.tensor(sampled_positions, device=device, dtype=torch.int64)
    def capture_forward(module, inputs, output):
        with torch.no_grad():
            sampled = output.detach().reshape(-1, output.shape[-1]).index_select(0, sample_index)
            if not model.disable_cap_logits:
                sampled = 23 * torch.sigmoid((sampled + 5) / 7.5)
            forward_samples.append(sampled)
    if mode != "speed":
        model.lm_head.register_forward_hook(capture_forward)
        report["forward_sample_positions"] = sampled_positions
        report["forward_sample_scope"] = "24 позиции каждого микробатча, весь словарь; итоговые logits после cap"
    torch.cuda.reset_peak_memory_stats(device)
    for ordinal, step in enumerate(steps):
        forward_samples.clear()
        manager.advance_schedule(step)
        routing = "threshold" if step >= main_args.et_threshold_warmup_steps >= 0 else main_args.et_selection_policy
        model.set_moe_routing_mode(routing)
        if hasattr(model, "reset_step_diagnostic_metrics"): model.reset_step_diagnostic_metrics()
        dist.barrier()
        started = time.perf_counter()
        manager.begin_gradient_accumulation()
        losses = []
        for microbatch in range(local_microbatches):
            if microbatch == local_microbatches-1: manager.activate_hooks(step)
            x, y = batches[(ordinal*local_microbatches+microbatch) % len(batches)]
            loss, aux = model(x.reshape(-1), y.reshape(-1), cumulative, manager.get_forward_args())
            losses.append(loss.detach())
            (loss / global_microbatches).backward()
        if mode == "speed":
            manager.synchronize_gradients()
            lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac, args.warmup_steps)
            manager.step_optimizers(step, lrm)
            model.step_complete(step=step, ema_start_steps=main_args.et_ema_start_steps,
                                threshold_warmup_steps=main_args.et_threshold_warmup_steps)
            seconds = elapsed_max(started, device)
            timing = dict(step_seconds=seconds)
        else:
            forward_backward = elapsed_max(started, device)
            started = time.perf_counter()
            manager.synchronize_gradients()
            communication = elapsed_max(started, device)
            gradient_replicas = replica_metrics(
                {n:p.grad for n,p in model.named_parameters() if p.grad is not None}, device, world)
            if not gradient_replicas["exact"] and rank == 0:
                write_json(output / f"gradient_mismatch_{step}.json", gradient_replicas)
            assert gradient_replicas["exact"], gradient_replicas
            gradient_report = None
            if step in capture and rank == 0:
                gradients = {n:p.grad for n,p in model.named_parameters() if p.grad is not None}
                if mode == "reference": save_tensors(output / f"grad_{step:06d}.pt", gradients)
                else: gradient_report = compare_file(reference / f"grad_{step:06d}.pt", gradients)
                del gradients
            dist.barrier()
            started = time.perf_counter()
            lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac, args.warmup_steps)
            manager.step_optimizers(step, lrm)
            model.step_complete(step=step, ema_start_steps=main_args.et_ema_start_steps,
                                threshold_warmup_steps=main_args.et_threshold_warmup_steps)
            optimizer = elapsed_max(started, device)
            timing = dict(forward_backward_seconds=forward_backward, gradient_sync_seconds=communication,
                          optimizer_and_cutoff_seconds=optimizer,
                          step_seconds=forward_backward+communication+optimizer)
        local_losses = torch.stack(losses)
        gathered = [torch.empty_like(local_losses) for _ in range(world)]
        dist.all_gather(gathered, local_losses)
        all_losses = torch.stack(gathered).transpose(0,1).reshape(-1).float().cpu()
        assert torch.isfinite(all_losses).all()
        row = dict(step=step, ordinal=ordinal, routing=routing, ws_short=manager.ws_short,
                   ws_long=manager.ws_long, lrm=lrm, losses=all_losses.tolist(),
                   mean_loss=all_losses.mean().item(), loss_per_token=all_losses.mean().item()/(main_args.device_bs*main_args.max_seq_len), warmup=step in warmups,
                   tokens_per_second=main_args.total_batch_size/timing["step_seconds"], **timing)
        if mode != "speed":
            assert len(forward_samples) == local_microbatches, len(forward_samples)
            local_outputs = torch.stack(forward_samples)
            gathered_outputs = [torch.empty_like(local_outputs) for _ in range(world)]
            dist.all_gather(gathered_outputs, local_outputs)
            all_outputs = torch.stack(gathered_outputs).transpose(0,1).reshape(
                global_microbatches, len(sampled_positions), -1)
            if rank == 0:
                values = {"sampled_logits": all_outputs}
                if mode == "reference": save_tensors(output / f"forward_{step:06d}.pt", values)
                else: row["logit_comparison"] = compare_file(reference / f"forward_{step:06d}.pt", values)
            del local_outputs, gathered_outputs, all_outputs
            forward_samples.clear()
            params = {n:p.detach() for n,p in model.named_parameters()}
            row["gradient_replicas"] = gradient_replicas
            row["replicas"] = replica_metrics(params, device, world)
            row["optimizer_replicas"] = replica_metrics(optimizer_values(model, manager), device, world)
            if rank == 0 and (not row["replicas"]["exact"] or not row["optimizer_replicas"]["exact"]):
                write_json(output / f"replica_mismatch_{step}.json", row)
            assert row["replicas"]["exact"], row["replicas"]
            assert row["optimizer_replicas"]["exact"], row["optimizer_replicas"]
            row["cutoff_replicas"] = replica_metrics(cutoff_values(model), device, world)
            assert row["cutoff_replicas"]["exact"], row["cutoff_replicas"]
            if rank == 0:
                if mode == "reference":
                    if step in capture: save_tensors(output / f"params_{step:06d}.pt", params)
                    save_tensors(output / f"cutoff_{step:06d}.pt", cutoff_values(model))
                else:
                    expected = torch.tensor(reference_records[step]["losses"])
                    difference = all_losses-expected
                    row["forward_comparison"] = dict(exact=torch.equal(all_losses, expected),
                        max_abs=difference.abs().max().item(), mean_abs=difference.abs().mean().item())
                    row["cutoff_comparison"] = compare_file(reference / f"cutoff_{step:06d}.pt", cutoff_values(model))
                    if step in capture:
                        row["gradient_comparison"] = gradient_report
                        row["parameter_comparison"] = compare_file(reference / f"params_{step:06d}.pt", params)
            del params
        if rank == 0:
            report["records"].append(row)
            write_json(output / "progress.json", report)
            short = {k:v for k,v in row.items() if k not in {"losses","cutoff_comparison","parameter_comparison","gradient_comparison","logit_comparison"}}
            for name in ("gradient_comparison","parameter_comparison","cutoff_comparison","logit_comparison"):
                if name in row: short[name] = {k:row[name][k] for k in ['exact','relative_l2','max_abs']}
            print("GPU_CHECK_STEP",json.dumps(short,ensure_ascii=False),flush=True)
        dist.barrier()
    memory = torch.tensor([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)],device=device,dtype=torch.int64)
    dist.all_reduce(memory,op=dist.ReduceOp.MAX)
    if rank == 0:
        report["peak_allocated_bytes"],report["peak_reserved_bytes"] = memory.cpu().tolist()
        if mode == "speed":
            groups = {}
            for row in report["records"]:
                if not row['warmup']: groups.setdefault(f"{row['routing']}_ws{row['ws_long']}",[]).append(row['step_seconds'])
            report['speed_summary']={name:dict(samples=len(times),median_seconds=statistics.median(times),
                mean_seconds=statistics.mean(times),min_seconds=min(times),max_seconds=max(times),
                tokens_per_second=main_args.total_batch_size/statistics.median(times)) for name,times in groups.items()}
        write_json(output / "complete.json",report)
        print("GPU_CHECK_COMPLETE",output,flush=True)
    dist.barrier()
