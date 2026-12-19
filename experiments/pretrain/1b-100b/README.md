# Pretrain: 1B ET-MoE (102.2B Tokens)

- **Model tag:** `d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100`
- **Architecture:** 11 layers (`first_layer_dense=true`), `model_dim=768`, 6 heads (`head_dim=128`), 32 routed + 1 shared expert (`G=2, E=16`), **1,000,293,503 params**
- **Schedule:** 195,000 steps × 524,288 tok/step = **102.24B tokens**, `seq_len=4096`, top-k → threshold switch at step 193,000, GPT-2 `r50k_base` tokenizer (50,257 vocab)
- **Corpus mix:** `dclm_edu_score3=70`, `finephrase_faq=25`, `dolmino_cranecode=4`, `nemotron_cc_math_4plus=1`
- **Final validation loss:** **2.4022** (391 points)
- **Full raw log:** [`raw.log.zst`](raw.log.zst) (6.40 MB zstd-19; decompresses byte-exact to 133.38 MB original log, SHA-256 verified in [`config.json`](config.json))
- **Checkpoints (off-Git):** [`checkpoints.json`](checkpoints.json) (49k, 98k, 147k, 195k + optimizer states)
- **Reproduce:** `./launch.sh` (see [`config.json`](config.json) and [`datasets.json`](datasets.json))

## Benchmark Progression

| Step | Tokens | Core 5 Base (`all_base`) | All Likelihood (`all_ll`) | Generative (`all_g`) | Overall (`avg_all`) | HellaSwag | ARC-Easy | PIQA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 49k | 25.7B | 0.55 | 0.42 | 0.02 | 0.29 | 0.40 | 0.59 | 0.65 |
| 98k | 51.4B | 0.56 | 0.43 | 0.03 | 0.30 | 0.42 | 0.60 | 0.67 |
| 147k | 77.1B | 0.57 | 0.43 | 0.03 | 0.31 | 0.45 | 0.62 | 0.68 |
| 195k (YaRN replay) | 102.2B | **0.58** | **0.43** | **0.04** | **0.31** | **0.46** | **0.63** | **0.66** |

## Training Curves & Diagnostics

![Validation Loss](plots/val_loss.png)

![Training Loss](plots/train_loss.png)

![Benchmark Progression](plots/benchmark_progression.png)

![Expert Load Balance](plots/expert_load.png)

![ET Routing Diagnostics](plots/et_diagnostics.png)

![Learning Rate](plots/learning_rate.png)

![Throughput](plots/throughput.png)
