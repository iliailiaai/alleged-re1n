# Pretrain: 8B ET-MoE (102.2B Tokens)

- **Model tag:** `d22_w1664_v2`
- **Architecture:** 22 layers (`depth=11, macro_blocks=2`, `first_layer_dense=true`), `model_dim=1664`, 13 heads (`head_dim=128`), 32 routed + 1 shared expert (`G=2, E=16`), **7,995,298,491 params**
- **Schedule:** 195,000 steps × 524,288 tok/step = **102.24B tokens**, `seq_len=4096`, top-k → threshold switch at step 193,000, GPT-2 `r50k_base` tokenizer (50,257 vocab)
- **Final validation loss:** **2.0763** (391 points)
- **Full raw log:** [`raw.log.zst`](raw.log.zst) (5.89 MB zstd-19; decompresses byte-exact to 132.90 MB original log, SHA-256 verified in [`config.json`](config.json))
- **Validation provenance:** [`validation_recovery/`](validation_recovery/) contains the frozen historical validation manifest, hashes, and DP1/DP4 verification evidence.
- **Reproduce:** `./launch.sh` (uses [`pretrain/launch.py`](../../../pretrain/launch.py) and [`configs/pretrain/d22_w1664_dp.json`](../../../configs/pretrain/d22_w1664_dp.json))

## Final Benchmark Results (195k steps, 102.2B tokens)

| Metric | 8B ET-MoE (102B) | 1B ET-MoE (102B) | SmolLM-1.7B (1T) | Qwen2-0.5B (7T) |
|---|---:|---:|---:|---:|
| **Overall (`avg_all`)** | **0.39** | 0.31 | 0.39 | 0.38 |
| **Core 5 Base (`all_base`)** | **0.67** | 0.58 | 0.69 | 0.58 |
| **All Likelihood (`all_ll`)** | **0.51** | 0.43 | 0.51 | 0.50 |
| ARC-Easy | **0.77** | 0.63 | 0.76 | 0.55 |
| HellaSwag | **0.63** | 0.46 | 0.66 | 0.49 |
| PIQA | **0.73** | 0.66 | 0.76 | 0.69 |
| BoolQ | **0.65** | 0.61 | 0.66 | 0.61 |
| WinoGrande | **0.58** | 0.52 | 0.61 | 0.57 |
| MMLU | **0.32** | 0.24 | 0.28 | 0.44 |
| TriviaQA | **0.23** | 0.06 | 0.25 | 0.01 |

## Training Curves & Diagnostics

![Validation Loss](plots/val_loss.png)

![Training Loss](plots/train_loss.png)

![Expert Load Balance](plots/expert_load.png)

![ET Routing Diagnostics](plots/et_diagnostics.png)

![Learning Rate](plots/learning_rate.png)

![Throughput](plots/throughput.png)
