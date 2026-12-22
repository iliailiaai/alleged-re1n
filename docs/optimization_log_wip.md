# Журнал оптимизации обучения `mx-alleged-re1n` (Planck B300)

Единый живой стейт всех замеров, MFU, профилирования, A/B-экспериментов и статуса веток. Обновляется после каждой волны экспериментов.

- **Каноническая репа (`home` + GitHub `iliailiaai/alleged-re1n`):** ветка `main` (`HEAD = 523a092`), WIP-ветка `wip/wave2-3-optimizations` (`c1d58cd`), архивный тег до рефакторинга `archive/pre-refactor` (`2791409`).
- **Чистая репа на Planck:** `~/projects/mx-alleged-re1n-clean` (синхронизирована с `a923589`)
- **Песочница Wave 2–4 на Planck:** `~/projects/mx-alleged-re1n-exp` (временная, после фиксации победителей будет удалена)
- **База MFU на B300:** пик BF16 Tensor Core = `2,250 TF/s` (все MFU ниже приведены относительно BF16-пика; в `pretrain/train.py` FLOPs считаются по реально сработавшим routed dispatches).

---

## 1. Прогресс 100% Lossless BF16 (`524,288 tok/step`, 1× B300)

| Этап / Конфиг | Репа / статус | Шаг (ms) | Throughput | MFU (`train.py`) | Peak HBM | Ускорение |
|---|---|---:|---:|---:|---:|---:|
| **8B baseline** (`bs=8, non_attn, diag=on`) | до оптимизаций | 5,474.5 ms | 95,769 tok/s | 21.5% | — | 1.00× |
| **8B Wave 1** (`a923589`, `default, bs=32, budg=0.92, MTP=3`) | **в `home` (`main`)** | 3,066.0 ms | 170,998 tok/s | 38.3% (`862.5 TF/s`) | ~276 GiB | 1.79× |
| **8B Wave 1** (`a923589`, `default, MTP=1`) | **в `home` (`main`)** | 3,046.0 ms | 172,127 tok/s | 38.6% (`868.2 TF/s`) | ~276 GiB | 1.80× |
| **8B Wave 1** (`a923589`, `max-autotune-no-cudagraphs`) | **в `home` (`main`)** | 2,998–3,003 ms | 174,590 tok/s | 39.2% (40.7% бенч) | ~276 GiB | 1.82× |
| **8B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `default, budg=0.92, MTP=3`) | `exp` (проверено) | 2,997.0 ms | 174,945 tok/s | 39.2% | ~276 GiB | 1.83× |
| **8B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `default, budg=0.92, MTP=1`) | `exp` (проверено) | 2,976.7 ms | 176,131 tok/s | 39.5% | ~276 GiB | 1.84× |
| **8B Wave 2** (`CSR MoE`, `max-autotune-no-cudagraphs, budg=0.92`) | `exp` (проверено) | 2,956.6 ms | 177,327 tok/s | 39.8% | ~276 GiB | 1.85× |
| **8B Wave 3** (`+ Chunked FP8 lm_head`, `default, budg=0.92, MTP=3`) | `exp` (в доработке FP32 `w`) | **2,929.3 ms** | **178,983 tok/s** | **40.1%** (`902.7 TF/s`) | **−20.3 GiB** | **1.87×** |
| **8B Wave 4** (`+ bmm_nt` zero-copy, `default, budg=0.92, MTP=3`) | `wip` (`97f8559`) | **2,968.0 ms** | **176,632 tok/s** | **39.6%** (`890.9 TF/s`) | ~236 GiB | **1.84×** |
| **1B baseline** (`d11_et32, non_attn`) | до оптимизаций | 1,243.0 ms | ~410,000 tok/s | 13.8% | — | 1.00× |
| **1B Wave 1** (`a923589`, `bs=64, default`) | **в `home` (`main`)** | 515.0 ms | 1,016,595 tok/s | 33.9% (`763.8 TF/s`) | ~154 GiB | 2.41× |
| **1B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `bs=64, max-autotune`) | `exp` (проверено) | **491.7 ms** | **1,066,265 tok/s** | **35.6%** (`801.1 TF/s`) | 154 GiB | **2.53×** |

### 1.1 Multi-GPU NCCL DDP (`2× B300`, GPU 4–5, `524,288 tok/step`, `default`)

| Модель / Режим | Steady `tok/s` (пик) | Шаг | MFU / GPU | Scaling vs 1 GPU | `val_loss@15` | Peak HBM |
|---|---:|---:|---:|---:|---:|---:|
| **1B 1× B300** (`replicated`) | 1,004k (1,011k) | 522 ms | 33.5% | 1.00× | `6.9674` | 154.4 GiB |
| **1B 2× B300 `replicated`** | 1,680k (1,730k) | 312 ms | 28.1% | 1.67× (83.7%) | `6.9642` | 152.8 GiB |
| **1B 2× B300 `sharded`** | **1,880k (1,923k)** | **278 ms** | **31.5% (32.1%)** | **1.87× (93.6%)** | **`6.9381`** | **153.3 GiB** |
| **8B 1× B300** (`bmm_nt`, `budg=0.92`) | 176.4k | 2,973 ms | 39.5% | 1.00× | `6.360` | ~236 GiB |
| **8B 2× B300 `replicated`** (`budg=0.92`) | 297.9k (299.7k) | 1,760 ms | 33.4% | 1.69× (84.4%) | `6.3659` | ~237 GiB |
| **8B 2× B300 `replicated` + async 256MB** (`budg=0.92`) | 302.2k (303.3k) | 1,729 ms | 34.0% | 1.71× (85.7%) | `6.3723` | ~237 GiB |
| **8B 2× B300 `sharded`** (`budg=0.92`) | 340.7k (345.2k) | 1,539 ms (`1,519 ms`) | 38.2% (38.7%) | 1.93× (96.6%) | `6.3616` | 237.8 GiB |
| **8B 2× B300 `sharded` + `MUON_OVERLAP + STREAM_AG`** (`budg=0.92`) | **342.0k (343.2k)** | **1,528 ms** | **38.5%** | **1.95× (97.3%!)** | **`6.3584`** | **213.8 GiB (−24 GiB!)** |

---

## 2. Научный A/B: FP8 / MXFP8 / RowWise (реальные данные `70/25/4/1`, 200 шагов 1B + скорость 8B)

Одинаковый seed и поток реальных данных; все FP8-режимы **не включены** в дефолт из-за деградации `val_loss`.

| Режим | 1B `val_loss` @ 200 | Δ vs BF16 | 8B шаг (B300) | Throughput 8B | MFU (шкала бенч / `train.py`) | Вывод |
|---|---:|---:|---:|---:|---:|---|
| **BF16 100% Lossless (`a923589`)** | **4.48132** | **0.00000** | 2,998–3,066 ms | 171–174.6k tok/s | 40.7% / 39.2% | Дефолт |
| **Blackwell MXFP8 (`fwd+dX` MXFP8, `dW` BF16, `max-autotune`)** | 4.49156 | +0.01024 | **2,780.8 ms** | **188,539 tok/s** | **43.9% / 42.3%** | +7.8% скорости, но +0.010 loss |
| **Blackwell MXFP8 (все 3 GEMM, `default`)** | 4.49498 | +0.01366 | 2,999.5 ms | 174,794 tok/s | 40.7% / 39.2% | `quant_col_t` упирается в L2; хуже и не быстрее |
| **RowWise FP8 (`fwd+dX`, `dW` BF16)** | 4.52629 | +0.04497 | 4,005.3 ms | 130,899 tok/s | ~30.5% / ~29.3% | Отклонено (медленнее и хуже) |
| **TensorWise Delayed-Scale FP8** | 4.57115 | +0.08983 | 2,632.5 ms | 199,160 tok/s | ~46.4% / ~44.6% | Отклонено (сильная деградация под `ReLU²` outliers) |

---

## 3. Профайлинг и Roofline 8B на B300 (`a923589`)

`4 × 695.5 ms` fwd+bwd + `286.6 ms` opt (`NorMuon` + `DistAdam`), ridge point B300 = `281 FLOP/Byte` (`2,250 TF/s` / `8 TB/s` HBM3e):
- **GEMM (QKV/O, MoE `bmm`, `lm_head`):** compute-bound (`873–1591 FLOP/Byte`).
- **Non-GEMM (~550–650 ms/шаг):** HBM-bandwidth bound (MoE gather/scatter, softcap+CE, `elementwise_kernel`, `rms_norm`, `NorMuon`).
- **Capacity-bound recompute (`act_mem_budget=0.92`):** ~150–200 ms/шаг лишнего пересчёта GEMM из-за нехватки ~20–40 ГБ HBM под `budg=1.00`.

### Проверенные компоненты Wave 2–3 (в `mx-alleged-re1n-exp`, ещё не закоммичены в `home`)
1. **Zero-Atomic Deterministic Triton CSR MoE Gather/Scatter + fused `shared_expert` (`training/moe_kernels.py`):**
   - `0.00e+00` bit-for-bit parity во всех 4 режимах (`topk`/`threshold`, `shared=True/False`, `fullgraph=True`).
   - Микробенч `5.020 ms → 1.061 ms` (**4.73×**), на 8B даёт ~−35..45 ms/шаг.
2. **Softcap+CE / MTP3 v2 (`training/softcap_ce.py`):**
   - Blackwell `tl.math.exp2` + 2D-grid backward (`BV=4096, nw=8`): BWD `19.17 → 7.92 ms` (**2.42×**), на 8B **−59.5 ms/шаг**.
3. **PolarExpress V4 (`training/kernels.py`):**
   - Blackwell `XXT` + симметричный полином `a*I + b*A + c*A^2` + чистый `torch.bmm(B_mat, X)` (убраны все 5 проходов `C.add_(X, alpha=a)`): `266.5 → 237.7 ms` (**−28.8 ms/шаг**, `cos=0.99986`).
4. **Liger-Style Chunked FP8 `lm_head` + `Softcap+CE/MTP3` (`training/chunked_lmhead.py`):**
   - Чанк `32768`, прямой `float8_e5m2` bwd + Triton 64×64 FP8 transpose (`10.4×` быстрее PyTorch).
   - Экономит **20.26 GiB** пиковой HBM (`42.87 → 22.61 GiB`) и ускоряет `default` при `budg=0.92` до `2,929.3 ms` (`40.1% MFU`).
   - Пофикшен баг масштабирования `eff_grad_s = grad_s`; прогон `budg=0.92/0.95/0.97/1.00` + `max-autotune` запущен на GPU 7 (`PID 1748983`).

### Отклонённые гипотезы (зафиксировано, чтобы не возвращаться)
- **Глобальный `TritonRMSNorm` (`custom_op`):** одиночно быстрее `1.69×` (`0.315 vs 0.531 ms`), но ломает вертикальный фьюжн Inductor с `residual_add` и `Q/K + RoPE` → падение 8B `174.9k → 158.4k tok/s` и 1B `1,016k → 813k tok/s`.
- **`torch.baddbmm(X, B, X, beta=a)` в PolarExpress:** медленнее (`7.19 vs 6.34 ms`), т.к. `beta!=0` отключает быстрейший `2cta` cuBLAS-кернел на Blackwell.
- **`torch._grouped_mm` для `topk` ET-MoE:** чуть медленнее `torch.bmm` при равных `M` на эксперт (`0.926 vs 1.018 ms` при `M=4096`).
- **`bs=64` на 8B (1× B300):** OOM даже при `budg=0.80` на 288 ГБ.

---

## 4. Сравнение `3:1` и `4:1` (`window : full` attention) на 8B

20 attention-слоёв (`H=13, D=128`), FA4 cute, `524,288 tok/step`:
- Текущий 8B (`16×1408 + 4×1664`): `357.5 ms` (`4k`) / `393.0 ms` (`8k`) / `406.0 ms` (`16k`).
- **`4:1` (`16×w=1024 + 4×FULL`):** `348.0 ms` (`4k`, **−10 ms**) / `440.1 ms` (`8k`) / `603.6 ms` (`16k`).
- **`3:1` (`15×w=1024 + 5×FULL`):** `368.2 ms` (`4k`, +11 ms) / `467.3 ms` (`8k`) / `664.5 ms` (`16k`).
- `All FULL` (`20×FULL`): `518.6 ms` (`4k`) / `885.1 ms` (`8k`) / `1,639.3 ms` (`16k`).

---

## 5. Валидация качества (7k 1B repro на GPU 6, `30b9410` — закрыто)

- `val_loss @ 7000`: **`2.6345`** vs исторический `2.6661` (**−0.0316**).
- 12-бенчмарковый `expanded` eval (`all_base: 0.5343 → 0.5451`, `all_ll: 0.4311 → 0.4409`, `all_g: 0.0140 → 0.0295`, `avg_all: 0.2921 → 0.3038`).
- Чекпоинт `7k_repro` удалён (`−7.9 GB`), логи и `eval_results/*.json` сохранены.

---

## 6. Активные задачи и очередь Wave 4

### В фоне на Planck
- **GPU 7 (`PID 1748983`, `logs/w3c_gpu7.log`):** `Chunked FP8 lm_head` (фикс `eff_grad_s`) + sweep `budg=0.92 / 0.95 / 0.97 / 1.00` (`default` и `max-autotune`).
- **GPU 6 (`PID 1477509`, `logs/w3_gpu6.log`):** `8B_W3_clean_b092_maxauto` и `b096_maxauto`.
- **CPU (`PID 2403923`, `PID 1476489`):** докачка 200B корпуса на NFS (`dclm` ~40%+, `finephrase_faq` resume ~82%+).

### Очередь Wave 4 (как только восстановится SSH на Planck)
1. Снять `stack_prof` на свободной GPU 6/7 и вскрыть:
   - **`76.4 ms/шаг`** — 21 вызов `at::native::elementwise_kernel`.
   - **`29.7 ms/шаг`** — одиночный `7.417 ms` `rms_norm` (точечно заменить только его, не ломая Q/K/residual фьюжн).
2. Проверить `Chunked FP8 lm_head` + `Single-Tensor ReluSqBmm` на `budg=1.00` (если одного `Chunked lm_head` чуть не хватит для `budg=1.00`).
3. Ускорить `NorMuon` (`237 ms → <190 ms`): сбатчить 20 attention `[4, 1664, 1664]` в `[80, 1664, 1664]` и сфьюзить `momentum_lerp + prep_pe_norm_t`.
4. Проверить `1B` с `Chunked FP8 lm_head` (цель `< 460 ms`, `> 1.14M tok/s`).
