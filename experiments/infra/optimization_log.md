# Журнал оптимизации обучения `alleged-re1n` (NVIDIA B300)

Единый журнал замеров, MFU, профилирования, A/B-экспериментов и инженерных решений по ускорению обучения.

- **Репозиторий:** `iliailiaai/alleged-re1n` — ветка `main` (Wave 5.5 влита в `4d0b507`, `--attn_pattern 4:1` по умолчанию с `da41509`), WIP-ветка `wip/wave2-3-optimizations` (`2e8f9d1`), архивный тег до рефакторинга `archive/pre-refactor` (`2791409`).
- **База MFU на B300:** пик BF16 Tensor Core = `2,250 TF/s` (все MFU ниже приведены относительно BF16-пика; в `pretrain/train.py` FLOPs считаются по реально сработавшим routed dispatches).

---

## 1. Прогресс 100% Lossless BF16 (`524,288 tok/step`, 1× B300)

| Этап / Конфиг | Статус | Шаг (ms) | Throughput | MFU (`train.py`) | Peak HBM | Ускорение |
|---|---|---:|---:|---:|---:|---:|
| **8B baseline** (`bs=8, non_attn, diag=on`) | до оптимизаций | 5,474.5 ms | 95,769 tok/s | 21.5% | — | 1.00× |
| **8B Wave 1** (`a923589`, `default, bs=32, budg=0.92, MTP=3`) | **в `main`** | 3,066.0 ms | 170,998 tok/s | 38.3% (`862.5 TF/s`) | ~276 GiB | 1.79× |
| **8B Wave 1** (`a923589`, `default, MTP=1`) | **в `main`** | 3,046.0 ms | 172,127 tok/s | 38.6% (`868.2 TF/s`) | ~276 GiB | 1.80× |
| **8B Wave 1** (`a923589`, `max-autotune-no-cudagraphs`) | **в `main`** | 2,998–3,003 ms | 174,590 tok/s | 39.2% (40.7% бенч) | ~276 GiB | 1.82× |
| **8B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `default, budg=0.92, MTP=3`) | **в `main` (`b6772e4`)** | 2,997.0 ms | 174,945 tok/s | 39.2% | ~276 GiB | 1.83× |
| **8B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `default, budg=0.92, MTP=1`) | **в `main` (`b6772e4`)** | 2,976.7 ms | 176,131 tok/s | 39.5% | ~276 GiB | 1.84× |
| **8B Wave 2** (`CSR MoE`, `max-autotune-no-cudagraphs, budg=0.92`) | **в `main` (`b6772e4`)** | 2,956.6 ms | 177,327 tok/s | 39.8% | ~276 GiB | 1.85× |
| **8B Wave 3** (`+ Chunked FP8 lm_head`, `default, budg=0.92, MTP=3`) | `wip` (в доработке FP32 `w`) | 2,929.3 ms | 178,983 tok/s | 40.1% (`902.7 TF/s`) | −20.3 GiB | 1.87× |
| **8B Wave 4** (`+ bmm_nt` zero-copy, `default, budg=0.92, MTP=3`) | **в `main` (`b6772e4`)** | 2,968.0 ms | 176,632 tok/s | 39.6% (`890.9 TF/s`) | ~236 GiB | 1.84× |
| **8B Wave 5.5** (`PE V5 + Chunked BF16 lm_head + Save-H ReLU² + CDT=1`, **`budg=1.00`**, `MTP=3`) | **в `main` (`4d0b507`)** | **2,861.0 ms** | **183,200 tok/s** | **41.1%** (`924.2 TF/s`) | **247.8 GiB** | **1.91×** |
| **1B baseline** (`d11_et32, non_attn`) | до оптимизаций | 1,243.0 ms | ~410,000 tok/s | 13.8% | — | 1.00× |
| **1B Wave 1** (`a923589`, `bs=64, default`) | **в `main`** | 515.0 ms | 1,016,595 tok/s | 33.9% (`763.8 TF/s`) | ~154 GiB | 2.41× |
| **1B Wave 2** (`CSR MoE + SoftcapV2 + PE V4`, `bs=64, max-autotune`) | **в `main` (`b6772e4`)** | **491.7 ms** | **1,066,265 tok/s** | **35.6%** (`801.1 TF/s`) | 154 GiB | **2.53×** |
| **1B Wave 5.5** (`+ Chunked BF16 lm_head + Save-H ReLU²`, `bs=64, default`) | **в `main` (`4d0b507`)** | ~495 ms | ~1,059,000 tok/s | ~35.3% | **94.8 GiB (−55.7 GiB!)** | 2.51× |

### 1.1 Multi-GPU NCCL DDP (`2× B300`, `524,288 tok/step`, `default`)

| Модель / Режим | Steady `tok/s` (пик) | Шаг | MFU / GPU | Scaling vs 1 GPU | `val_loss@15` | Peak HBM |
|---|---:|---:|---:|---:|---:|---:|
| **1B 1× B300** (`replicated`) | 1,004k (1,011k) | 522 ms | 33.5% | 1.00× | `6.9674` | 154.4 GiB |
| **1B 2× B300 `replicated`** | 1,680k (1,730k) | 312 ms | 28.1% | 1.67× (83.7%) | `6.9642` | 152.8 GiB |
| **1B 2× B300 `sharded`** | **1,880k (1,923k)** | **278 ms** | **31.5% (32.1%)** | **1.87× (93.6%)** | **`6.9381`** | **153.3 GiB** |
| **8B 1× B300** (`bmm_nt`, `budg=0.92`) | 176.4k | 2,973 ms | 39.5% | 1.00× | `6.360` | ~236 GiB |
| **8B 2× B300 `replicated`** (`budg=0.92`) | 297.9k (299.7k) | 1,760 ms | 33.4% | 1.69× (84.4%) | `6.3659` | ~237 GiB |
| **8B 2× B300 `replicated` + async 256MB** (`budg=0.92`) | 302.2k (303.3k) | 1,729 ms | 34.0% | 1.71× (85.7%) | `6.3723` | ~237 GiB |
| **8B 2× B300 `sharded`** (`budg=0.92`) | 340.7k (345.2k) | 1,539 ms (`1,519 ms`) | 38.2% (38.7%) | 1.93× (96.6%) | `6.3616` | 237.8 GiB |
| **8B 2× B300 `sharded` + `MUON_OVERLAP + STREAM_AG`** (`budg=0.92`) | 342.0k (343.2k) | 1,528 ms | 38.5% | 1.95× (97.3%) | `6.3584` | 213.8 GiB (−24 GiB) |
| **8B 2× B300 `sharded` Wave 5.5** (`budg=1.00`, `CDT=1`) | **354.4k** | **1,479 ms** | **39.7%** (`893.8 TF/s`) | **1.93× (96.7% vs 183.2k)** | parity ok | **233.4 GiB (`budg=1.00`!)** |

### 1.2 Multi-GPU NCCL DDP (`4× B300`, `524,288 tok/step`, `default` если не указано иное)

| Модель / Режим | Steady `tok/s` (пик) | Шаг | MFU / GPU | Scaling vs 1 GPU | `val_loss@15` | Peak HBM |
|---|---:|---:|---:|---:|---:|---:|
| **1B 4× B300 `sharded` + `MUON_OVERLAP`** (`bs=32, accum=1`) | 3.01M–3.23M | 162–174 ms | 25.1–27.0% | 3.00–3.22× | `6.9398` | 76.7 GiB |
| **8B 4× B300 `replicated`** (base, `budg=0.92`) | 463k (471k) | 1,132 ms | 26.0% | 2.62× (65.6%) | `6.3846` | ~236 GiB |
| **8B 4× B300 `sharded`** (base, старый `max_chunk=6`, `budg=0.92`) | 618–642k | 816–849 ms | 34.6–36.0% | 3.55–3.64× (~90%) | `6.3713` | 210.7 GiB |
| **8B 4× B300 `sharded` + `MUON_OVERLAP + STREAM_AG + max_chunk=4`** (`budg=0.92`) | 635–660.5k | 794–825 ms | 35.6–37.0% | 3.60–3.74× (90–93.6%) | `6.3666` | **182.5 GiB (−28.2 GiB!)** |
| **8B 4× B300 `sharded` + `MUON_OVERLAP + max_chunk=4`** (`budg=1.00`, `default`) | 656–668.0k | 785–799 ms | 36.8–37.4% | 3.72–3.79× (93.0–94.7%) | `6.3611` | 258.7 GiB (влезло) |
| **8B 4× B300 `sharded` Wave 5.5** (`budg=1.00`, `default + CDT=1`) | **672–678k** | **773–780 ms** | **37.7–38.0%** | **3.70× (92.5% vs 183.2k)** | parity ok | **203.4 GiB (−55.3 GiB!)** |
| **8B 4× B300 `sharded` + `MUON_OVERLAP`** (`budg=1.00`, `max-autotune-no-cudagraphs`) | 645–655k | 800–813 ms | 36.2–36.7% | 3.66–3.71× | `6.3695` | 257.8 GiB |

**Ключевые выводы по DDP:**
- **`sharded` vs `replicated` на DP4:** `+44.3%` к скорости (`463k → 668k tok/s` до Wave 5.5, далее до **`678k tok/s`**).
- **Балансировка `max_chunk = world_size` + `STREAM_AG`:** убрала простой 4-го ранга на 6/7 MoE-групп и срезала пик памяти на **−28.2 GiB** (`210.7 → 182.5 GiB`), благодаря чему на DP4 впервые чисто влез **`act_mem_budget=1.00`** без OOM (`258.7 GiB`, а в Wave 5.5 — **`203.4 GiB`**).
- **Сохранение/резюм `sharded` чекпоинта (`2× B300` NCCL, 1B):** на нечётном шаге 5 (`optim_000005_rank{0,1}.pt`) шаг 6 совпал с непрерывным прогоном до `0.000000` (`8.963682` vs `8.963682`, `val_loss@10: 7.3049` vs `7.3046`); на чётном шаге 6 сохранён и загружен rank-local sidecar `pending_000006_rank{0,1}.pt`.
- **`max-autotune-no-cudagraphs` на DP4** проиграл `default` (`655k` vs `668k`, долгая компиляция + предупреждения `triton_mm` shared memory) — для DP4 используем `--compile_mode default` + `TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1`.

---

## 2. Научный A/B: FP8 / MXFP8 / RowWise (реальные данные `70/25/4/1`, 200 шагов 1B + скорость 8B)

Одинаковый seed и поток реальных данных; все FP8-режимы **не включены** в дефолт из-за деградации `val_loss`.

| Режим | 1B `val_loss` @ 200 | Δ vs BF16 | 8B шаг (1× B300) | Throughput 8B | MFU (шкала бенч / `train.py`) | Вывод |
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

### Проверенные компоненты Wave 2–4 (влито в `main`)
1. **Zero-Atomic Deterministic Triton CSR MoE Gather/Scatter + fused `shared_expert` (`training/moe_kernels.py`):**
   - `0.00e+00` bit-for-bit parity во всех 4 режимах (`topk`/`threshold`, `shared=True/False`, `fullgraph=True`).
   - Микробенч `5.020 ms → 1.061 ms` (**4.73×**), на 8B даёт ~−35..45 ms/шаг.
2. **Softcap+CE / MTP3 v2 (`training/softcap_ce.py`):**
   - Blackwell `tl.math.exp2` + 2D-grid backward (`BV=4096, nw=8`): BWD `19.17 → 7.92 ms` (**2.42×**), на 8B **−59.5 ms/шаг**.
3. **PolarExpress V4 (`training/kernels.py`):**
   - Blackwell `XXT` + симметричный полином `a*I + b*A + c*A^2` + чистый `torch.bmm(B_mat, X)` (убраны все 5 проходов `C.add_(X, alpha=a)`): `266.5 → 237.7 ms` (**−28.8 ms/шаг**, `cos=0.99986`).
4. **Zero-copy `bmm_nt` (`training/bmm_nt.py`):**
   - Считает `dw = bmm(dout.T, x)` сразу в contiguous `[E, H, D]` без лишнего копирования градиентов экспертов.
5. **Liger-Style Chunked FP8 `lm_head` + `Softcap+CE/MTP3` (`wip/wave2-3-optimizations`):**
   - Чанк `32768`, прямой `float8_e5m2` bwd + Triton 64×64 FP8 transpose (`10.4×` быстрее PyTorch).
   - Экономил **20.26 GiB** пиковой HBM (`42.87 → 22.61 GiB`) и ускорял `default` при `budg=0.92` до `2,929.3 ms` (`40.1% MFU`), но оставлен в `wip` — в Wave 5.5 заменён на 100% lossless BF16 chunked `lm_head` + save-`h` `ReLU²`, который оказался быстрее (`2,861 ms`, **41.1% MFU**) без квантизации.

### Отклонённые гипотезы (зафиксировано, чтобы не возвращаться)
- **Глобальный `TritonRMSNorm` (`custom_op`):** одиночно быстрее `1.69×` (`0.315 vs 0.531 ms`), но ломает вертикальный фьюжн Inductor с `residual_add` и `Q/K + RoPE` → падение 8B `174.9k → 158.4k tok/s` и 1B `1,016k → 813k tok/s`.
- **`torch.baddbmm(X, B, X, beta=a)` в PolarExpress:** медленнее (`7.19 vs 6.34 ms`), т.к. `beta!=0` отключает быстрейший `2cta` cuBLAS-кернел на Blackwell.
- **`torch._grouped_mm` для `topk` ET-MoE:** чуть медленнее `torch.bmm` при равных `M` на эксперт (`0.926 vs 1.018 ms` при `M=4096`).
- **`bs=64` на 8B (`1× B300`):** OOM даже при `budg=0.80`.

---

## 4. Сравнение `3:1` и `4:1` (`window : full` attention) на 8B

20 attention-слоёв (`H=13, D=128`), FA4 cute, `524,288 tok/step`:
- Предыдущий 8B (`16×1408 + 4×1664`): `357.5 ms` (`4k`) / `393.0 ms` (`8k`) / `406.0 ms` (`16k`).
- **`4:1` (`16×w=1024 + 4×FULL`):** `348.0 ms` (`4k`, **−10 ms**) / `440.1 ms` (`8k`) / `603.6 ms` (`16k`). **Влито в `main` (`b6772e4`) и включено по умолчанию (`da41509`: `--attn_pattern 4:1 --attn_local_window 1024`).**
- **`3:1` (`15×w=1024 + 5×FULL`):** `368.2 ms` (`4k`, +11 ms) / `467.3 ms` (`8k`) / `664.5 ms` (`16k`).
- `All FULL` (`20×FULL`): `518.6 ms` (`4k`) / `885.1 ms` (`8k`) / `1,639.3 ms` (`16k`).

---

## 5. Валидация качества

### 5.1 7k 1B repro (`30b9410` — закрыто)
- `val_loss @ 7000`: **`2.6345`** vs исторический `2.6661` (**−0.0316**).
- 12-бенчмарковый `expanded` eval (`all_base: 0.5343 → 0.5451`, `all_ll: 0.4311 → 0.4409`, `all_g: 0.0140 → 0.0295`, `avg_all: 0.2921 → 0.3038`).

### 5.2 7k 1B `--attn_pattern 4:1 --attn_local_window 1024` (`4× B300` DP4 — победа по всем агрегатам)
- `val_loss @ 7000`: **`2.6275`** vs `7k_repro` `2.6345` (**−0.0070 nats лучше** на каждом замере с шага 375 по 7000).
- 12-бенчмарковый `expanded` eval (`summarize.py --digits 4`):
  - **`avg_all`**: **`0.3016`** vs `0.2999` (`7k_repro`) / `0.2892` (`7k`) — **`+0.0017`**
  - **`all_base`** (Core 5): **`0.5543`** vs `0.5452` / `0.5343` — **`+0.0091` (+0.91 pp)**
  - **`all_ll`**: **`0.4212`** vs `0.4201` / `0.4115` — **`+0.0011`**
  - **`all_g`**: **`0.0325`** vs `0.0295` / `0.0140` — **`+0.0030`**
  - Наибольший рост на задачах с контекстом: BoolQ `56.27% → 59.57%` (`+3.30 pp`), WinoGrande `51.07% → 53.28%` (`+2.21 pp`), TriviaQA `1.40% → 3.15%` (`+1.75 pp`), SQuADv2 F1 `5.86% → 6.47%` (`+0.61 pp`).

### 5.3 Wave 5.5 — 1B 200-step A/B parity на реальных данных (`70/25/4/1`, `1× B300`)
- Baseline (`b6772e4`): `val_loss @ 200 = 3.6832`, peak HBM `150.5 GiB`.
- Wave 5.5 (`PE V5 + zero-copy NorMuon + 1-call cutoff_sync + async loss_stats + Chunked BF16 lm_head + Save-H ReLU²`): **`val_loss @ 200 = 3.6779`** (`−0.0053`, нулевой дрейф), peak HBM **`94.8 GiB`** (`−55.7 GiB` HBM).

---

## 6. Компоненты Wave 5.5 (100% lossless BF16, влито в `4d0b507`)

1. **PolarExpress V5 (`training/kernels.py`):** Triton 2D `sqsum` + 64×64 tiled transpose+scale (`4.21×`, `max_diff=0.0`), компактные нижнетреугольные `_sym_xxt_v5_kernel` / `_sym_poly_v5_kernel` (`BM=128, BN=256`, без пустых CTA), без финального `.clone()`.
2. **Zero-copy `NorMuon` `step_p2` + переиспользование `stacked_params` (`training/optimizers.py`):** убирает копии и self-copy при `chunk_size == 1`, срезает `opt` на 8B DP4 с `83–87 ms → 72–74 ms`.
3. **1-call packed `cutoff_sync` + sync-free `finalize_cutoff_accumulation` + async `loss_stats` `all_reduce` (`training/distributed.py`, `model/moe.py`, `pretrain/train.py`):** убирает все mid-step CPU-GPU sync-и (`.item()`, `.tolist()`, двойной `all_reduce`).
4. **Lossless Chunked BF16 `lm_head + Softcap+CE/MTP3` (`training/softcap_ce.py`, `model/gpt.py`):** режет пик HBM `lm_head` на **−16.3 GiB** (`28.85 → 12.54 GB`) при нулевом замедлении и FP32-аккумуляции `dw`.
5. **Memory-saving Triton `relu2` (`save-h`) (`training/relu2.py`, `model/moe.py`, `model/layers.py`):** сохраняет только `h = relu(z)^2` (уже нужен `W2`), в bwd считает `dz = dh * 2 * sqrt(h)` (`fwd max_diff=0.0`, `bwd cos=0.999998`), экономя **~25 GiB** активаций и впервые открывая **`act_mem_budget=1.00`** на `1×` и `2×` B300 (`183.2k tok/s / 41.1% MFU` на `1× B300` и `354.4k tok/s / 39.7% MFU` на DP2).
