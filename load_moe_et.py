import os

from torch import nn

from checkpoint_manager import load_checkpoint
from common import get_base_dir, replay_yarn_to_final
from gpt_moe_et import GPT
from training_schedulers import get_final_ws


def load_model(step, dirname):
    base_dir = get_base_dir()
    output_dirname = dirname
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
    resume_from_step = step
    device = "cuda:0"

    print(f"Load checkpoint {resume_from_step}")
    model_data, _, meta_data = load_checkpoint(checkpoint_dir, resume_from_step, device, load_optimizer=False, rank=0)

    ws = get_final_ws(meta_data["step"], meta_data["num_scheduled"], meta_data["ws_schedule"], meta_data["ws_final"])

    cfg = meta_data["model_config"]

    model: nn.Module = GPT(
        vocab_size=cfg.vocab_size,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        model_dim=cfg.hidden_size,
        use_paired_head=bool(getattr(cfg, "use_paired_head", False)),
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        seq_len=cfg.seq_len,
        max_seq_len=cfg.max_seq_len,
        block_size=cfg.block_size,
        world_size=1,
        device=device,
        ws=ws,
    ).cuda()

    for m in model.modules():
        if isinstance(m, (nn.Embedding, nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()

    model.load_state_dict(model_data, strict=True)
    replay_yarn_to_final(model)
    return model
