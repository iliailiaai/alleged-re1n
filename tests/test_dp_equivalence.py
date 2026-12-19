import copy
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from training.distributed import accumulation_steps, reduce_gradients, ReplicatedGradientAccumulator, synchronize_cutoff_accumulators, capture_pending_gradients, restore_pending_gradients
from training.optimizers import DistAdam, NorMuon
from model.moe import ExpertThresholdMoeLayer
from cpu_optimizer_kernels import kernel_references


class FakeTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, docs, prepend, num_threads):
        return [[prepend] + [int(x) for x in doc.split()] for doc in docs]


@pytest.mark.parametrize("split", ["train", "val"])
def test_stream_matches_legacy_dp1_and_exact_resume(tmp_path, monkeypatch, split):
    import data.dataloader as legacy
    import data.global_dataloader as global_dl
    sources = []
    for idx, (name, rows, rg_size) in enumerate([("small", 3, 3), ("other", 7, 4)]):
        file = tmp_path / (name + ".parquet")
        docs = [" ".join(str(100 * idx + 10 * i + j + 1) for j in range(i % 4 + 2)) for i in range(rows)]
        pq.write_table(pa.table({"text": docs}), file, row_group_size=rg_size)
        sources.append(SimpleNamespace(name=name, ratio=idx + 1, text_column="text", parquet_paths=(str(file),)))
    for module in (legacy, global_dl):
        monkeypatch.setattr(module, "get_corpus_specs", lambda: sources)
        monkeypatch.setattr(module, "get_weighted_corpus_sources", lambda *a, **kw: sources)
        monkeypatch.setattr(module, "get_tokenizer", lambda *a: FakeTokenizer())
    monkeypatch.setenv(split.upper() + "_CORPUS_MIX_WEIGHTS", "small=1,other=2")
    def loader(world, rank, state=None, layout="global_microbatches"):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        monkeypatch.setenv("WORLD_SIZE", str(world))
        gen = legacy.tokenizing_distributed_data_loader_with_state(
            2, 4, split, "fake", tokenizer_batch_size=2, device="cpu",
            resume_state_dict=state, distributed_layout=layout)
        return gen, next(gen)
    old, first = loader(1, 0, layout="row_groups")
    reference = [first] + [next(old) for _ in range(47)]
    for world in (1, 2, 4):
        streams = [loader(world, rank) for rank in range(world)]
        states = None
        for group in range(8):
            states = []
            for rank, (stream, first) in enumerate(streams):
                batch = first if group == 0 else next(stream)
                expected = reference[group * world + rank]
                assert torch.equal(batch[0], expected[0])
                assert torch.equal(batch[1], expected[1])
                states.append(batch[2])
            assert all(state == states[0] for state in states)
        snapshot = copy.deepcopy(states[0])
        for restored_world in (1, 4):
            resumed = [loader(restored_world, rank, snapshot)[1] for rank in range(restored_world)]
            for rank, batch in enumerate(resumed):
                expected = reference[8 * world + rank]
                assert torch.equal(batch[0], expected[0])
                assert torch.equal(batch[1], expected[1])


def test_global_batch():
    assert accumulation_steps(524288, 8, 4096, 1) == 16
    assert accumulation_steps(524288, 8, 4096, 4) == 4
    with pytest.raises(ValueError):
        accumulation_steps(524288, 64, 4096, 4)


class TinyET(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfg = SimpleNamespace(num_experts=5, use_shared_expert=True,
                              moe_intermediate_size=8, et_granularity=2, et_expansion=2,
                              et_router_activation="sigmoid", et_selection_policy="topk",
                              et_cutoff_ema_alpha=0.99, et_capacity_factor=0.5,
                              et_disable_diag_metrics=True)
        self.moe = ExpertThresholdMoeLayer(4, 5, cfg).float()
        self.ve_gate_bank = torch.nn.Parameter(torch.zeros(10, 13, 12))
        self.unused = torch.nn.Parameter(torch.zeros(3))
        for p in self.parameters():
            p.label = "all"

    def forward(self, x):
        y, _ = self.moe(x)
        return y + self.ve_gate_bank.mean() * x


class NoMuon:
    def step_p1(self): pass
    def step_p2(self): pass
    def step_p3(self): pass


def assert_states_equal(actual, expected, atol=3e-6, rtol=3e-5):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for k in actual:
            assert_states_equal(actual[k], expected[k], atol, rtol)
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected): assert_states_equal(a, b, atol, rtol)
    else:
        assert actual == expected


def cpu_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=120))
    torch.manual_seed(1729)
    model = TinyET()
    reference = copy.deepcopy(model)
    for p, q in zip(model.parameters(), reference.parameters()):
        for name in ("label", "lr_mul", "wd_mul"):
            if hasattr(p, name): setattr(q, name, getattr(p, name))
    opt = DistAdam(model.parameters(), ["all"], [[0.5, 0.95]], lr=0.001, replicated=True)
    ref_opt = DistAdam(reference.parameters(), ["all"], [[0.5, 0.95]], lr=0.001, replicated=True)
    accumulator = ReplicatedGradientAccumulator(model.parameters())
    max_grad_error = max_param_error = max_loss_error = 0.0
    for step in range(6):
        accumulator.begin()
        if step == 3:
            for m in (model, reference): m.moe.selection_policy = "threshold"
        generator = torch.Generator().manual_seed(100 + step)
        xs = [torch.randn(16, 4, generator=generator) for _ in range(16)]
        ys = [torch.randn(16, 4, generator=generator) for _ in range(16)]
        expected_losses = []
        for x, y in zip(xs, ys):
            loss = (reference(x) - y).square().mean()
            expected_losses.append(loss.detach())
            (loss / 16).backward()
        for i in range(rank, 16, 4):
            loss = (model(xs[i]) - ys[i]).square().mean()
            max_loss_error = max(max_loss_error, abs(float(loss.detach() - expected_losses[i])))
            torch.testing.assert_close(loss.detach(), expected_losses[i], atol=3e-6, rtol=3e-5)
            (loss / 16).backward()
        accumulator.finish()
        for p, q in zip(model.parameters(), reference.parameters()):
            if q.grad is None:
                assert p.grad is None
                continue
            max_grad_error = max(max_grad_error, float((p.grad - q.grad).abs().max()))
            torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-5)
        # Production Adam accumulates across even steps and updates on odd steps.
        if step % 2:
            if step == 3:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
            opt.step(NoMuon()); ref_opt.step(NoMuon())
            model.zero_grad(set_to_none=True); reference.zero_grad(set_to_none=True)
        synchronize_cutoff_accumulators([model.moe])
        model.moe.finalize_cutoff_accumulation()
        reference.moe.finalize_cutoff_accumulation()
        torch.testing.assert_close(model.moe.cutoff_ema, reference.moe.cutoff_ema, atol=3e-6, rtol=3e-5)
        assert model.moe.cutoff_ema_updates.item() == step + 1
        for p, q in zip(model.parameters(), reference.parameters()):
            max_param_error = max(max_param_error, float((p - q).detach().abs().max()))
            torch.testing.assert_close(p, q, atol=3e-6, rtol=3e-5)
        assert_states_equal(opt.state_dict(), ref_opt.state_dict())
        # Replicas must match each other exactly, even where DP1 differs by roundoff.
        flat = torch.cat([p.detach().view(-1) for p in model.parameters()])
        gathered = [torch.empty_like(flat) for _ in range(4)]
        dist.all_gather(gathered, flat)
        assert all(torch.equal(flat, other) for other in gathered)
        if step in (2, 3):
            from training.checkpointing import save_checkpoint, load_checkpoint
            save_checkpoint(output, step, model.state_dict(), opt.state_dict(),
                            {"optimizer_layout": "replicated", "next_step": step + 1, "pending_gradients": capture_pending_gradients(model)},
                            rank=rank, replicated_optimizer=True)
            dist.barrier()
            weights, optimizer, meta = load_checkpoint(output, step, "cpu", load_optimizer=True,
                                                       rank=rank, replicated_optimizer=True)
            model.load_state_dict(weights); opt.load_state_dict(optimizer)
            model.zero_grad(set_to_none=True)
            restore_pending_gradients(model, meta["pending_gradients"])
            assert meta["next_step"] == step + 1
    # Independently verify NorMuon keeps complete state, including padding-sensitive groups.
    torch.manual_seed(7)
    ps = [torch.nn.Parameter(torch.randn(4, 4).bfloat16()) for _ in range(3)]
    for p in ps: p.label = "mlp"
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    for p in qs: p.label = "mlp"
    muon = NorMuon(ps, custom_sizing=False, replicated=True, kernels=kernel_references())
    ref_muon = NorMuon(qs, custom_sizing=False, replicated=True, kernels=kernel_references())
    ap = torch.nn.Parameter(torch.ones(3, 4))
    aq = torch.nn.Parameter(ap.detach().clone())
    ap.label = aq.label = "lm_head"
    adam = DistAdam([ap], ["lm_head"], [[0.5, 0.95]], replicated=True)
    ref_adam = DistAdam([aq], ["lm_head"], [[0.5, 0.95]], replicated=True)
    for step in range(3):
        for index, (p, q) in enumerate(zip(ps, qs)):
            base = torch.arange(16).view(4, 4).float() / 32 + index / 4 + step / 8
            p.grad = (base + rank / 8).bfloat16()
            q.grad = (base + 1.5 / 8).bfloat16()
        reduce_gradients(ps, bucket_bytes=32, average=True)
        if step % 2:
            ap.grad = aq.grad = torch.ones(3, 4)
            adam.step(muon); ref_adam.step(ref_muon)
            assert torch.equal(ap, aq)
        else:
            muon.step(); ref_muon.step()
        for p, q in zip(ps, qs): assert torch.equal(p, q)
        assert_states_equal(muon.state_dict(), ref_muon.state_dict(), atol=0, rtol=0)
        assert muon.param_groups[0]["momentum_buffer"].shape[0] == 3
        if step == 1:
            saved_muon = copy.deepcopy(muon.state_dict())
            muon.reset()
            muon.load_state_dict(saved_muon)
    conditional = torch.nn.Parameter(torch.zeros(3))
    conditional.grad = torch.ones(3) if rank == 0 else None
    reduce_gradients([conditional])
    assert torch.equal(conditional.grad, torch.ones(3))
    from cpu_full_model import check_full_model
    check_full_model(rank)
    if rank == 0:
        files = list(Path(output).glob("optim_*"))
        assert len(files) == 2 and all(file.name.endswith("rank0.pt") for file in files)
        print(f"CPU DP4: max loss error={max_loss_error:.3g}; max gradient error={max_grad_error:.3g}; max parameter error={max_param_error:.3g}; NorMuon exact; replicas exact", flush=True)
    dist.destroy_process_group()


def test_gloo_dp4_forward_backward_optimizer_ema_and_checkpoint(tmp_path):
    mp.spawn(cpu_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path / "ckpt")), nprocs=4, join=True)


def test_launch_config_changes_only_distribution():
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("dp_launcher", root / "scripts/launch_d22_w1664_dp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    one = module.build_launch(1, "0", "/corpus", "same", seed=123)
    four = module.build_launch(4, "0,1,2,3", "/corpus", "same", seed=123)
    assert one["training"] == four["training"]
    assert one["gradient_accumulation_steps"] == 16
    assert four["gradient_accumulation_steps"] == 4
    config = one["training"]
    assert (config["depth"], config["macro_blocks"], config["model_dim"], config["device_bs"]) == (11, 2, 1664, 8)
    assert config["num_iterations"] == 195000
    assert config["save_every"] == 24000
    assert Path(config["val_snapshot"]).name == "d22_w1664_v2"
    assert one["environment"]["VAL_TOKENIZER_BATCH_SIZE"] == "1"
    assert config["warmup_steps"] == 500 and config["warmdown_ratio"] == 0.997
    assert config["et_threshold_warmup_steps"] == 193000
    assert config["total_batch_size"] * config["num_iterations"] == 102236160000
    from training.schedulers import get_lrm, get_ws
    for step in (0, 499, 500, 65000, 130000, 193000, 195000):
        assert get_lrm(step, config["num_iterations"], config["warmdown_ratio"], config["warmup_steps"]) == get_lrm(step, 195000, 0.997, 500)
        assert get_ws(step, config["num_iterations"], (3, 7, 11), 13) == get_ws(step, 195000, (3, 7, 11), 13)


def test_d22_1664_parameter_shapes_on_meta(monkeypatch):
    monkeypatch.setenv("FLASH_ATTN_BACKEND", "naive")
    monkeypatch.setenv("DISABLE_FP8", "1")
    from cpu_full_model import config_for, make_gpt
    cfg = config_for(22, 1664, 13, 16)
    with torch.device("meta"):
        model = make_gpt(cfg, 1664, 13, 50280, "meta")
    assert sum(p.numel() for p in model.parameters()) == 7995298491
    assert tuple(model.ve_gate_bank.shape) == (10, 13, 12)
    assert tuple(model.scalars.shape) == (69,)


def test_profile_is_accepted_by_actual_trainer_parser():
    import argparse
    import ast
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("dp_launcher_parser", root / "scripts/launch_d22_w1664_dp.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launch = launcher.build_launch(4, "0,1,2,3", "/corpus", "comparison", seed=123)
    tree = ast.parse((root / "train_gpt_moe_et.py").read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "str2bool":
            nodes.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "parser" for t in node.targets):
            nodes.append(node)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "parser" and fn.attr == "add_argument":
                nodes.append(node)
    namespace = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "trainer_cli", "exec"), namespace)
    parsed = namespace["parser"].parse_args(launch["command"][4:])
    assert isinstance(parsed.total_batch_size, int) and parsed.total_batch_size == 524288
    for key, value in launch["training"].items():
        assert getattr(parsed, key) == value


@pytest.fixture
def frozen_snapshot(tmp_path):
    import json
    import numpy as np
    from training.validation_snapshot import sha256_file
    tokens = (np.arange(8)[:, None] * 100 + np.arange(7)).astype("<u4")
    path = tmp_path / "microbatches.npy"
    np.save(path, tokens, allow_pickle=False)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "format": "et_validation_v1",
        "evaluation": {"device_bs": 2, "max_seq_len": 3, "eval_tokens": 48, "tokenizer_from": "fake"},
        "tokens": {"file": path.name, "sha256": sha256_file(path), "microbatches": 8},
    }))
    return tmp_path, tokens


def test_frozen_validation_preserves_microbatch_boundaries(frozen_snapshot):
    from training.validation_snapshot import FrozenValidation
    path, tokens = frozen_snapshot
    snapshot = FrozenValidation(path, 2, 3, 48, "fake")
    for world in (1, 4):
        seen = []
        for rank in range(world):
            batches = list(snapshot.loader("cpu", rank=rank, world_size=world))
            assert len(batches) == 8 // world
            for index, (x, y) in zip(range(rank, 8, world), batches):
                assert x.tolist() == tokens[index, :-1].reshape(2, 3).tolist()
                assert y.tolist() == tokens[index, 1:].reshape(2, 3).tolist()
                seen.append(index)
        assert sorted(seen) == list(range(8))
    # Repeated evaluation must restart at the same batch.
    for _ in range(2):
        x, y = next(snapshot.loader("cpu", rank=0, world_size=1))
        assert x.flatten().tolist() == list(range(6))
        assert y.flatten().tolist() == list(range(1, 7))
    with pytest.raises(ValueError, match="split evenly"):
        next(snapshot.loader("cpu", rank=0, world_size=3))


def test_frozen_validation_rejects_changed_config_or_tokens(frozen_snapshot):
    from training.validation_snapshot import FrozenValidation
    path, _ = frozen_snapshot
    with pytest.raises(ValueError, match="mismatch for device_bs"):
        FrozenValidation(path, 1, 3, 48, "fake")
    with pytest.raises(ValueError, match="mismatch for tokenizer_from"):
        FrozenValidation(path, 2, 3, 48, "different")
    token_file = path / "microbatches.npy"
    data = bytearray(token_file.read_bytes())
    data[-1] ^= 1
    token_file.write_bytes(data)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        FrozenValidation(path, 2, 3, 48, "fake")
