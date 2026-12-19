# A/B Equivalence Report (Archive Reference vs Candidate)

## Tokenizer, Dataloaders & Schedulers (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| gpt2_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| gpt2_decoded | 0.000e+00 | 0.000e+00 | PASS |  |
| conv_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| conv_mask | 0.000e+00 | 0.000e+00 | PASS |  |
| chat_str | 0.000e+00 | 0.000e+00 | PASS |  |
| sched_ws | 0.000e+00 | 0.000e+00 | PASS |  |
| sched_lrm | 0.000e+00 | 0.000e+00 | PASS |  |
| sched_mom | 0.000e+00 | 0.000e+00 | PASS |  |
| sched_final_ws | 0.000e+00 | 0.000e+00 | PASS |  |
| yarn_factor1 | 0.000e+00 | 0.000e+00 | PASS |  |
| yarn_factor2 | 0.000e+00 | 0.000e+00 | PASS |  |
| yarn_attn_scale | 0.000e+00 | 0.000e+00 | PASS |  |
| dl_row_groups_x | 0.000e+00 | 0.000e+00 | PASS |  |
| dl_row_groups_y | 0.000e+00 | 0.000e+00 | PASS |  |
| dl_global_x | 0.000e+00 | 0.000e+00 | PASS |  |
| dl_global_y | 0.000e+00 | 0.000e+00 | PASS |  |

## Model Forward/Backward — topk (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| block_activations | 0.000e+00 | 0.000e+00 | PASS |  |
| moe_routing | 0.000e+00 | 0.000e+00 | PASS |  |
| final_logits | 0.000e+00 | 0.000e+00 | PASS |  |
| training_loss | 0.000e+00 | 0.000e+00 | PASS |  |
| gradients | 0.000e+00 | 0.000e+00 | PASS |  |

## Model Forward/Backward — threshold (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| block_activations | 0.000e+00 | 0.000e+00 | PASS |  |
| moe_routing | 0.000e+00 | 0.000e+00 | PASS |  |
| final_logits | 0.000e+00 | 0.000e+00 | PASS |  |
| training_loss | 0.000e+00 | 0.000e+00 | PASS |  |
| gradients | 0.000e+00 | 0.000e+00 | PASS |  |

## Pretrain 5 Steps (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| step_grad_norms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_lrms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_momentums | 0.000e+00 | 0.000e+00 | PASS |  |
| cutoff_states | 0.000e+00 | 0.000e+00 | PASS |  |
| adam_state | 0.000e+00 | 0.000e+00 | PASS |  |
| muon_state | 0.000e+00 | 0.000e+00 | PASS |  |
| updated_weights | 0.000e+00 | 0.000e+00 | PASS |  |

## SFT Pipeline 3 Steps (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| epoch_batches | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_inputs | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_targets | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_seqlens | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_n_supervised | 0.000e+00 | 0.000e+00 | PASS |  |
| step_lrms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_grads | 0.000e+00 | 0.000e+00 | PASS |  |
| updated_weights | 0.000e+00 | 0.000e+00 | PASS |  |

## Alignment / HyPO 3 Steps (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| real_po_batch | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_logps | 0.000e+00 | 0.000e+00 | PASS |  |
| hypo_losses_by_beta | 0.000e+00 | 0.000e+00 | PASS |  |
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_policy_grads | 0.000e+00 | 0.000e+00 | PASS |  |
| updated_policy_weights | 0.000e+00 | 0.000e+00 | PASS |  |
| ref_weights_max_drift | 0.000e+00 | 0.000e+00 | PASS |  |
| ref_had_any_grad | 0.000e+00 | 0.000e+00 | PASS |  |

## Inference Engine (CPU)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| rendered_text | 0.000e+00 | 0.000e+00 | PASS |  |
| rendered_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| padded_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| filtered_logits | 0.000e+00 | 0.000e+00 | PASS |  |
| greedy_events | 0.000e+00 | 0.000e+00 | PASS |  |
| sample_events | 0.000e+00 | 0.000e+00 | PASS |  |
| legacy_generate_ids | 0.000e+00 | 0.000e+00 | PASS |  |

## Model Forward/Backward — topk (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| block_activations | 0.000e+00 | 0.000e+00 | PASS |  |
| moe_routing | 0.000e+00 | 0.000e+00 | PASS |  |
| final_logits | 0.000e+00 | 0.000e+00 | PASS |  |
| training_loss | 0.000e+00 | 0.000e+00 | PASS |  |
| gradients | 0.000e+00 | 0.000e+00 | PASS |  |

## Pretrain 1 Step (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| step_grad_norms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_lrms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_momentums | 0.000e+00 | 0.000e+00 | PASS |  |
| cutoff_states | 0.000e+00 | 0.000e+00 | PASS |  |
| adam_state | 0.000e+00 | 0.000e+00 | PASS |  |
| muon_state | 0.000e+00 | 0.000e+00 | PASS |  |
| updated_weights | 0.000e+00 | 0.000e+00 | PASS |  |

## Triton Polar Express & Variance Kernels (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| xxt_out | 0.000e+00 | 0.000e+00 | PASS |  |
| ba_out | 0.000e+00 | 0.000e+00 | PASS |  |
| polar_express_out | 0.000e+00 | 0.000e+00 | PASS |  |
| variance_out | 0.000e+00 | 0.000e+00 | PASS |  |
| second_momentum | 0.000e+00 | 0.000e+00 | PASS |  |

## SFT Pipeline 1 Step (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| epoch_batches | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_inputs | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_targets | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_seqlens | 0.000e+00 | 0.000e+00 | PASS |  |
| batch0_n_supervised | 0.000e+00 | 0.000e+00 | PASS |  |
| step_lrms | 0.000e+00 | 0.000e+00 | PASS |  |
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_grads | 0.000e+00 | 0.000e+00 | PASS |  |
| updated_weights | 0.000e+00 | 0.000e+00 | PASS |  |

## Alignment / HyPO 1 Step (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| real_po_batch | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_logps | 0.000e+00 | 0.000e+00 | PASS |  |
| hypo_losses_by_beta | 0.000e+00 | 0.000e+00 | PASS |  |
| step_losses | 0.000e+00 | 0.000e+00 | PASS |  |
| first_step_policy_grads | 3.576e-06 | 5.742e-10 | PASS |  |
| updated_policy_weights | 1.025e-02 | 1.573e-06 | PASS |  |
| ref_weights_max_drift | 0.000e+00 | 0.000e+00 | PASS |  |
| ref_had_any_grad | 0.000e+00 | 0.000e+00 | PASS |  |

## Inference Engine (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| rendered_text | 0.000e+00 | 0.000e+00 | PASS |  |
| rendered_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| padded_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| filtered_logits | 0.000e+00 | 0.000e+00 | PASS |  |
| greedy_events | 0.000e+00 | 0.000e+00 | PASS |  |
| sample_events | 0.000e+00 | 0.000e+00 | PASS |  |
| legacy_generate_ids | 0.000e+00 | 0.000e+00 | PASS |  |

## Real 1B 195k Checkpoint Forward + Greedy (CUDA RTX 3060)

| Component | Max abs diff | Mean abs diff | Status | Detail |
|---|---:|---:|:---:|---|
| param_count | 0.000e+00 | 0.000e+00 | PASS |  |
| logits | 0.000e+00 | 0.000e+00 | PASS |  |
| top10_next | 0.000e+00 | 0.000e+00 | PASS |  |
| generated_ids | 0.000e+00 | 0.000e+00 | PASS |  |
| cutoff_states | 0.000e+00 | 0.000e+00 | PASS |  |
