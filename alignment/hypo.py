"""HyPO (Hybrid Preference Optimization) loss and validation helpers."""

import os

import torch
import torch.nn.functional as F


def _per_seq_response_log_probs(
    model,
    inputs,
    targets,
    cum_seqlens,
    response_mask,
    *,
    schedule_cfg=None,
    pos=None,
):
    """Return length-normalized log-prob of the response for each sequence.

    logits = model(inputs, seqlens=cum_seqlens, schedule_cfg=schedule_cfg, pos=pos) -> (T, V)
    token_log_prob[t] = log p(targets[t] | inputs[:t+1])
    Per-sequence response log-prob = sum(token_log_prob * response_mask) / sum(response_mask)
    """
    logits = model(inputs, target_seq=None, seqlens=cum_seqlens, schedule_cfg=schedule_cfg, pos=pos)
    if logits.dim() == 3:
        logits = logits.squeeze(0)

    log_probs = F.log_softmax(logits.float(), dim=-1)

    gather_targets = targets.clone()
    gather_targets[response_mask == 0] = 0
    token_log_probs = log_probs.gather(1, gather_targets.unsqueeze(1)).squeeze(1)
    token_log_probs = token_log_probs * response_mask.float()

    n_seqs = cum_seqlens.size(0) - 1
    seq_ids = torch.zeros(inputs.size(0), dtype=torch.long, device=inputs.device)
    for i in range(n_seqs):
        seq_ids[cum_seqlens[i] : cum_seqlens[i + 1]] = i

    per_seq_log_prob = torch.zeros(n_seqs, device=inputs.device)
    per_seq_len = torch.zeros(n_seqs, device=inputs.device)
    per_seq_log_prob.scatter_add_(0, seq_ids, token_log_probs * response_mask.float())
    per_seq_len.scatter_add_(0, seq_ids, response_mask.float())

    return per_seq_log_prob / per_seq_len.clamp(min=1)


def hypo_loss(policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, beta):
    delta_theta = policy_logps_c - policy_logps_r
    delta_ref = ref_logps_c - ref_logps_r
    loss = -F.logsigmoid(beta * (delta_theta - torch.clamp(delta_ref, min=0)))

    return loss, delta_theta, delta_ref


def run_po_val(
    model,
    ref_model,
    val_sub,
    sft_val_sub,
    cfg,
    device,
    val_schedule,
    *,
    po_beta: float,
    po_pretrain_val_mix: str,
    po_pretrain_val_tokens: int,
    run_sft_val_fn,
    run_pretrain_val_fn,
) -> dict:
    """Evaluate HyPO loss and accuracy on PO val, plus SFT and pretrain forgetting metrics."""
    model.eval()
    if ref_model is not None:
        ref_model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_margin = 0.0
    total_ref_margin = 0.0
    total_pairs = 0

    with torch.no_grad():
        for b in val_sub.iter_batches():
            c, r = b["chosen"], b["rejected"]
            policy_logps_c = _per_seq_response_log_probs(
                model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"],
                schedule_cfg=val_schedule, pos=c.get("pos"),
            )
            policy_logps_r = _per_seq_response_log_probs(
                model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"],
                schedule_cfg=val_schedule, pos=r.get("pos"),
            )
            ref_logps_c = _per_seq_response_log_probs(
                ref_model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"],
                schedule_cfg=val_schedule, pos=c.get("pos"),
            )
            ref_logps_r = _per_seq_response_log_probs(
                ref_model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"],
                schedule_cfg=val_schedule, pos=r.get("pos"),
            )
            loss, delta_theta, delta_ref = hypo_loss(
                policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, po_beta
            )
            n = delta_theta.size(0)
            total_loss += float(loss.sum().item())
            total_acc += float((delta_theta > 0).float().sum().item())
            total_margin += float(delta_theta.sum().item())
            total_ref_margin += float(delta_ref.sum().item())
            total_pairs += n

    sft_val_loss, sft_val_losses = run_sft_val_fn(model, sft_val_sub, val_schedule)

    prev_mix = os.environ.get("VAL_CORPUS_MIX_WEIGHTS")
    os.environ["VAL_CORPUS_MIX_WEIGHTS"] = po_pretrain_val_mix
    try:
        pretrain_val_loss = run_pretrain_val_fn(model, cfg, device, val_schedule, po_pretrain_val_tokens)
    finally:
        if prev_mix is None:
            os.environ.pop("VAL_CORPUS_MIX_WEIGHTS", None)
        else:
            os.environ["VAL_CORPUS_MIX_WEIGHTS"] = prev_mix

    model.train()
    total_pairs = max(1, total_pairs)

    return {
        "loss": total_loss / total_pairs,
        "acc": total_acc / total_pairs,
        "margin": total_margin / total_pairs,
        "ref_margin": total_ref_margin / total_pairs,
        "sft_val_loss": sft_val_loss,
        "sft_val_losses": sft_val_losses,
        "pretrain_val_loss": pretrain_val_loss,
    }
