# d11-et32 layers (`gpt_moe_et.py`)

Глобальные параметры: `model_dim=768`, `n_heads=6`, `head_dim=128`, `block_size=128`, ET `G=2, E=16` -> 32 routed + 1 shared expert, `expert_dim=1536`, routed/topk в среднем=1 + shared, `paired_head=OFF`, `disable_mtp=true`.

| Слой | Внимание        | Окно (bm)   | key_offset | MLP/MoE                    | value_embed | attn_gate | ve_gate | особое                                                              |
|-----:|-----------------|-------------|------------|----------------------------|-------------|-----------|---------|--------------------------------------------------------------------|
| 0    | CausalSelfAttn  | short       | выкл       | **DenseMLP** (d_ff=3072)    | ve[1]       | ag[0]     | veg[0]  | first_layer_dense; residual = (λ0 + x0_0)·x                        |
| 1    | CausalSelfAttn  | short       | выкл       | ET MoE (32R+1S, d=1536)    | ve[2]       | ag[1]     | veg[1]  | —                                                                  |
| 2    | CausalSelfAttn  | short       | выкл       | ET MoE                     | —           | ag[2]     | —       | —                                                                  |
| 3    | CausalSelfAttn  | **long**    | **вкл**    | ET MoE                     | —           | ag[3]     | —       | **skip_in**: сохраняет x для skip-связи                            |
| 4    | CausalSelfAttn  | short       | выкл       | ET MoE                     | —           | ag[4]     | —       | —                                                                  |
| 5    | CausalSelfAttn  | short       | выкл       | ET MoE                     | —           | ag[5]     | —       | —                                                                  |
| 6    | **None**        | —           | —          | ET MoE                     | —           | None      | —       | **skip_out**: x += skip_gate · skip_conn (из L3)                    |
| 7    | CausalSelfAttn  | short       | выкл       | ET MoE                     | —           | ag[6]     | —       | **backout_layer**: здесь сохраняется x_backout                     |
| 8    | CausalSelfAttn  | short       | выкл       | ET MoE                     | ve[0]       | ag[7]    | veg[2]  | —                                                                  |
| 9    | CausalSelfAttn  | short       | выкл       | ET MoE                     | ve[1]       | ag[8]    | veg[3]  | —                                                                  |
| 10   | CausalSelfAttn  | **long**    | **вкл**    | ET MoE                     | ve[2]       | ag[9]    | veg[4]  | финальный слой; lm_head/logits после                               |

Компоненты вне блоков: `embed`/`lm_head` (tied до `split_embed` ~2/3 обучения), 3× `value_embeds` (подаются на слои 0,1,8,9,10), `smear_gate` (смаз входа), `skip_gate` (L6), `backout` (вычитает `backout_lambda·x_backout` после цикла), `yarn` (RoPE для всех слоёв), `yarn_paired_head` (создан, но выключен — paired_head=OFF).

Расписание окон меняет short/long в процессе обучения: `[1,3] -> [3,7] -> [5,11] -> [6,13]`, затем validation-extend до 20.