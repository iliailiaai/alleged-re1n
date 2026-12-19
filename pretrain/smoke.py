"""Короткое обучение полной модели на неповторяющемся реальном английском корпусе."""
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from pretrain.dp_check import (
    cutoff_values,
    elapsed_max,
    optimizer_values,
    replica_metrics,
    write_json,
)
from training.schedulers import get_lrm
from training.validation_snapshot import sha256_file


def run_train_smoke(model, manager, main_args, args, device, rank, world, cfg):
    assert (os.getuid(),os.getgid())==(1003,1004)
    assert world==4 and main_args.optimizer_layout=='replicated'
    assert main_args.et_sync_cutoff_state and main_args.data_layout=='global_microbatches'
    assert main_args.total_batch_size==524288 and main_args.device_bs==8 and main_args.max_seq_len==4096
    assert args.num_scheduled_iterations==195000 and args.warmup_steps==500
    root=Path(cfg['output']);corpus=Path(cfg['corpus']);manifest=json.loads((corpus/'manifest.json').read_text())
    if rank==0:
        root.mkdir(parents=True,exist_ok=True)
        assert not (root/'complete.json').exists()
    dist.barrier()
    data={}
    for split in ['train','val']:
        entry=manifest['files'][split];path=corpus/entry['file']
        assert sha256_file(path)==entry['sha256']
        data[split]=np.load(path,mmap_mode='r')
        assert list(data[split].shape)==entry['shape'] and data[split].dtype==np.dtype('<u4')
    assert data['train'].shape==(190*16,32769) and data['val'].shape==(32,32769)
    assert main_args.tokenizer_from==manifest['tokenizer_from'] and manifest['train_val_overlap_documents']==0
    cumulative=torch.arange(0,32769,4096,device=device,dtype=torch.int32)
    report=dict(mode='train_smoke',uid=os.getuid(),world_size=world,seed=main_args.seed,
        parameter_count=sum(p.numel() for p in model.parameters()),global_batch_tokens=524288,
        steps=190,scheduled_iterations=args.num_scheduled_iterations,warmup_steps=args.warmup_steps,
        corpus_manifest=manifest,records=[],validation=[],source='FineWeb-Edu',fp8_training=True,
        validation_note='Штатный model.eval(): FP32 cross-entropy, lm_head без FP8; фиксированный независимый val, окна текущего schedule.')
    def batch(split,index):
        t=torch.from_numpy(data[split][index].astype(np.int64)).to(device)
        return t[:-1],t[1:]
    def evaluate(completed_steps):
        saved={n:b.detach().clone() for n,b in model.named_buffers()}
        model.eval();started=time.perf_counter()
        with torch.random.fork_rng(devices=[device]),torch.no_grad():
            losses=[]
            for i in range(rank,len(data['val']),world):
                x,y=batch('val',i);loss,_=model(x,y,cumulative,manager.get_forward_args());losses.append(loss.double())
            total=torch.stack(losses).sum();dist.all_reduce(total)
            loss=(total/len(data['val'])).item();assert np.isfinite(loss)
            changed=[]
            for n,b in model.named_buffers():
                if not torch.equal(b,saved[n]):changed.append(n);b.copy_(saved[n])
        model.train()
        row=dict(completed_steps=completed_steps,trained_tokens=completed_steps*524288,loss_per_token=loss,
                 target_tokens=len(data['val'])*32768,seconds=elapsed_max(started,device),restored_buffers=changed)
        if rank==0:
            report['validation'].append(row);write_json(root/'progress.json',report);print('SMOKE_VAL',json.dumps(row),flush=True)
    manager.advance_schedule(0);model.set_moe_routing_mode(main_args.et_selection_policy);model.train()
    torch.cuda.reset_peak_memory_stats(device)
    if rank==0:print('SMOKE_START',json.dumps({k:v for k,v in report.items() if k not in ['corpus_manifest','records','validation']},ensure_ascii=False),flush=True)
    evaluate(0)
    total_started=time.perf_counter()
    for step in range(190):
        manager.advance_schedule(step);model.set_moe_routing_mode(main_args.et_selection_policy)
        if hasattr(model,'reset_step_diagnostic_metrics'):model.reset_step_diagnostic_metrics()
        dist.barrier();started=time.perf_counter();manager.begin_gradient_accumulation();losses=[]
        for micro in range(4):
            if micro==3:manager.activate_hooks(step)
            x,y=batch('train',step*16+micro*world+rank)
            loss,_=model(x,y,cumulative,manager.get_forward_args());losses.append(loss.detach().double())
            (loss/16).backward()
        manager.synchronize_gradients()
        lrm=get_lrm(step,args.num_scheduled_iterations,args.cooldown_frac,args.warmup_steps)
        manager.step_optimizers(step,lrm)
        model.step_complete(step=step,ema_start_steps=main_args.et_ema_start_steps,threshold_warmup_steps=main_args.et_threshold_warmup_steps)
        seconds=elapsed_max(started,device)
        total=torch.stack(losses).sum();dist.all_reduce(total);loss=(total/524288).item();assert np.isfinite(loss)
        row=dict(step=step,completed_steps=step+1,trained_tokens=(step+1)*524288,loss_per_token=loss,lrm=lrm,
                 seconds=seconds,tokens_per_second=524288/seconds,ws_long=manager.ws_long)
        if rank==0:
            report['records'].append(row);write_json(root/'progress.json',report);print('SMOKE_STEP',json.dumps(row),flush=True)
        if step+1 in [10,25,50,100,150,190]:evaluate(step+1)
    report['wall_seconds_after_initial_eval']=elapsed_max(total_started,device)
    report['final_replicas']=replica_metrics({n:p.detach() for n,p in model.named_parameters()},device,world)
    report['final_optimizer_replicas']=replica_metrics(optimizer_values(model,manager),device,world)
    report['final_cutoff_replicas']=replica_metrics(cutoff_values(model),device,world)
    assert all(report[k]['exact'] for k in ['final_replicas','final_optimizer_replicas','final_cutoff_replicas'])
    memory=torch.tensor([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)],device=device,dtype=torch.int64)
    dist.all_reduce(memory,op=dist.ReduceOp.MAX)
    if rank==0:
        report['peak_allocated_bytes'],report['peak_reserved_bytes']=memory.cpu().tolist()
        rows=report['records'];times=[r['seconds'] for r in rows[2:]]
        report['summary']=dict(first_train_loss=rows[0]['loss_per_token'],last_train_loss=rows[-1]['loss_per_token'],
            first10_train_mean=statistics.mean(r['loss_per_token'] for r in rows[:10]),
            last10_train_mean=statistics.mean(r['loss_per_token'] for r in rows[-10:]),
            initial_val_loss=report['validation'][0]['loss_per_token'],final_val_loss=report['validation'][-1]['loss_per_token'],
            median_step_seconds=statistics.median(times),tokens_per_second=524288/statistics.median(times),
            train_tokens=190*524288,updates_with_nonzero_lr=189)
        write_json(root/'complete.json',report);print('SMOKE_COMPLETE',json.dumps(report['summary']),flush=True)
    dist.barrier()
