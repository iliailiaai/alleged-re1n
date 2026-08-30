Запуск:
MACRO_BLOCKS=4 GPU=6 DEVICE_BS=16 ./scripts/train_d_et32_r50k_100_eval.sh




Расхождения (по убыванию подозрительности)
1. Сегменты внимания: претрейн — cum_seqlens = arange(0, B*T+1, T) — равномерные сегменты по 4096 (непрерывный поток). SFT — иррегулярные сегменты 30..4096 (до 568 доков/батч). Это единственное, что видит FA4 varlen по-другому.
2. Роутинг MoE: претрейн (train) — topk; SFT — принудительно threshold. Threshold-путь делает полный sort (num_experts × 131k) + index_add_ диспатч, вместо дешёвого topk.
3. Targets: претрейн — все валидные id; SFT — -100 (проверил: F.cross_entropy с ignore_index=-100 безопасен, тут parity).
4. torch.compile: претрейн non_attn (mlp/moe скомпилированы), SFT — off (всё eager).
5. step_complete: претрейн threshold_warmup_steps=4000, SFT — 0 (влияет только на sync cutoff, не на NaN).
6. MTP в конце претрейна = [1] → loss-граф идентичен SFT. Parity.
7. pos=None в обоих циклах — smear/key_offset без границ доков в обоих. Parity.
Ключевой вывод из биссекции
Флаки-NaN: backward-only, все параметры разом, loss конечный, недетерминированно (батч 6 упал в одном прогоне и чист в другом). Это классический паттерн чтения неинициализированной памяти в backward-кернеле — и главный кандидат — FA4 cute backward на иррегулярных сегментах (претрейн с uniform-4096 его не триггерит). Мои «прямые тесты чистые» — слабое доказательство: я гонял каждый батч лишь 1-3 раза, а флаки-рейт ~1/10 на шаг.
План экспериментов (дешёвые, GPU 7)
1. Repro-rate: гонять падающие батчи (idx 6, 9) forward+backward 30 раз подряд, считать NaN. Получим локальный репро без продакшен-цикла.
2. Uniform-segment тест: те же токены, но cum_seqlens = arange(0, T+1, 4096). NaN-рейт → 0 = виноват FA4 на иррегулярных сегментах.
3. Topk тест: продакшен-цикл с topk вместо threshold. Чисто = виноват threshold-роутинг.
4. Дальше — по результату: либо репорт/обход FA4 (например, chunk'ить сегменты), либо чинить роутинг. Guard (skip-on-NaN) — в любом случае как страховка.




Что я проверил
1. SFT-данные (sft_data.py + tokenizer.py):
- Каждый assistant-turn заканчивается <|assistant_end|> (id 50263).
- Этот токен включён в supervised mask (mask=1), то есть модель обучается его предсказывать.
- Я декодировал несколько шардов — структура чистая:
...critical in the field of nutrition and dietetics.<|assistant_end|>
2. PO-данные (po_dataloader.py):
- render_conversation используется и для chosen, и для rejected.
- Выборки тоже заканчиваются на <|assistant_end|>.
3. interact.py:
- После фикса в --instruct режиме eos_token_id = <assistant_end>.
- В answer() добавил пост-обрезку по <|assistant_end|>, <|user_start|>, <|system_start|> и только что добавил <|endoftext|>.
Что на самом деле происходит
В твоих примерах виден чёткий паттерн:
<нормальный ответ>
...Do you want to know... :D! :)! :)! ...
<|endoftext|>
The Battle of Gettysburg (1863)...
<|endoftext|>
Skip Navigation Bar...
Модель не выдаёт <|assistant_end|> как стоп. Вместо этого она возвращается к pretrain-поведению:
- в pretrain разделитель документов — <|endoftext|>;
- после <|endoftext|> в её «голове» может идти произвольный текст (статьи, веб-штампы и т.д.).
То есть <|endoftext|> для неё — естественная граница документа, а <|assistant_end|> — новый спецтокен, который она пока слабо использует как стоп.
Почему так
Скорее всего, комбинация факторов:
1. Pretrain replay в SFT. d11-et32-instruct-pr тренировался с PRETRAIN_REPLAY=1, и в pretrain-батчах стоп-токен — <|endoftext|>. Модель видит оба режима, и pretrain-приор сильнее.
2. <|assistant_end|> — новый спецтокен. Его эмбеддинги и lm_head-веса инициализированы случайно; за одну эпоху SFT (дефолт EPOCHS=1) модель могла недостаточно крепко выучить его как стоп.
3. Только ~0.8% документов обрезаны по max_tokens=4096, так что truncation не главная причина.
Что сделал сейчас
- Добавил <|endoftext|> в пост-обрезку answer() в interact.py. Теперь хотя бы Gettysburg / веб-мусор после <|endoftext|> не будет показываться.
- py_compile проходит.
Что реально починит проблему
1. Убрать pretrain replay из финальной SFT/PO стадии. В state.md для PO как раз PRETRAIN_REPLAY=0 — это правильно.
2. Потренировать SFT дольше, чем 1 эпоха, либо на чистом SFT-корпусе без replay.
3. Усилить сигнал стоп-токена — например, взвесить лосс на позиции, предсказывающей <|assistant_end|>, выше остальных assistant-токенов.
4. Проверить, какой чекпоинт ты тестишь. Если это base/pretrain или ранняя SFT-итерация — такое поведение ожидаемо.



Что проверил
1. Генерация на d11-et32-instruct-pr/step_6965, prompt "What is the photosynthesis?":
- Модель выдаёт связный ответ.
- <|assistant_end|> не генерирует.
- На границе, где должен был бы быть <|assistant_end|>, top-5 токенов — продолжение: \n, But, I, The, So.
- Логпроб <|assistant_end|> на этих позициях: -12.6 … -22.7, в то время как логпроб <|endoftext|>: -7.1 … -18.9.
2. SFT-лосс на <|assistant_end|>:
- Взял первый батч SFT: 106127 supervised-токенов, из них 331 — позиции, где target = <|assistant_end|>.
- Средний CE loss на supervised-токенах: 1.08.
- Средний CE loss именно на <|assistant_end|>-позициях: 11.24.
- То есть пайплайн даёт лосс, но модель его почти не учит.
3. Нормы весов special tokens:
lm_head norm:
<|endoftext|>     19.9
base token         ~22.5
<|assistant_end|>   9.25
<|user_start|>      9.06
<|assistant_start|> 9.31
Те же цифры для embed. Chat-спецтокены имеют веса значительно меньше, чем base/<|endoftext|>. Это признак того, что они недообучены.
Вывод
Ты прав — дело не в pretrain replay. Проблема в том, что модель не выучила <|assistant_end|> как стоп-токен.
Пайплайн формально правильный:
- токен ставится,
- target строится,
- loss считается.
Но на практике <|assistant_end|> — это новый спецтокен, добавленный уже в SFT. Он составляет всего ~0.3% supervised-токенов в батче, и за одну эпоху SFT его embedding/lm-head не выучились. Модель продолжает использовать сильный pretrain-приор: разделитель документов — <|endoftext|>, а не <|assistant_end|>.
Поэтому:
- в одном случае она просто продолжает отвечать;
- в другом генерирует <|endoftext|> и дальше — pretrain-style мусор (Conservapedia, WordPress и т.д.).
Как чинить
Быстрый инференс-фикс (уже частично сделан):
- interact.py теперь использует <|assistant_end|> как EOS и обрезает по <|endoftext|>. Это убирает явный мусор, но само по себе не заставляет модель останавливаться в нужном месте.
Настоящий фикс — обучение:
1. Увеличить вес лосса на <|assistant_end|> в SFT (и желательно в PO). Например, позиции, где target = <|assistant_end|>, считать с весом 5–10.
2. Больше эпох SFT на чистом SFT-корпусе (PRETRAIN_REPLAY=0), чтобы special tokens выучились.
3. Инициализация <|assistant_end|> от <|endoftext|>: скопировать embedding/lm_head веса <|endoftext|> в <|assistant_end|> перед дообучением. Это даст сильный стартовый приор «граничный токен».




Разобрался. Ты был прав насчёт SFT — токен кладётся, но модель его не выучивает.
Про <|assistant_end|>
<|assistant_end|> — это новый chat-спецтокен, добавленный в SFT. В pretrain его не было. Pretrain использовал только <|endoftext|> как разделитель документов. Поэтому у модели сильный pretrain-приор именно на <|endoftext|>, а <|assistant_end|> она видит только в SFT/PO.
Что показали запуски
1. SFT-лосс на <|assistant_end|> есть, но модель его не учит:
- средний CE loss на supervised-токенах: 1.08
- средний CE loss на позициях, где target = <|assistant_end|>: 11.24
- top-5 предсказаний в этих позициях: \n, But, I, The, So — то есть модель предпочитает продолжать, а не останавливаться.
2. Нормы весов special tokens:
<|endoftext|>     ~20
base token        ~22.5
<|assistant_end|>  ~9.25
Chat-спецтокены недообучены.


logit bias - 15 







1. Macro-blocks реализованы и N=1 бит-идентичен
- Добавлен --macro_blocks N (default 1, depth = 11×N) в train_gpt_moe_et.py + gpt_moe_et.py.
- Паритет N=1 подтверждён на GPU6: state_dict (724 ключа) полностью совпадает с pre-change версией, loss идентичен (diff=0.0).
- Forward N=4 (44 слоя) работает: eval loss ~10.83, без NaN.

2. Был баг конфига — исправлен
- macro_blocks попал только в user_config (для логирования), а не в config (который сохраняется и уходит в GPT). Из-за этого модель строилась с macro_blocks=1, macro_block_size=44 → attn_gate_w=None в forward. Исправлено добавлением полей в config dict.

3. Главная проблема сейчас: NaN при train (не eval)
- Eval forward (без backward) — нормальный loss, без NaN.
- Train (backward + optimizer step) — NaN после step 1, даже с --grad_clip 1.0.
- NaN начинается в blocks.30.moe.experts.*.weight (expert-веса, оптимизатор NorMuon).
- N=1 с тем же setup выживает (grad_norm 2963 на step 1, не NaN), N=4 падает (grad_norm 6336 → NaN).

4. Root cause найден — polar_express (NorMuon, Newton-Schulz/Polar)
- polar_express даёт NaN при батче смешанных zero/nonzero градиентов (split_baddbmm=True).
- У MoE с capacity_factor=0.5 + 40 routed слоёв × 32 эксперта, часть экспертов не получает токенов за grad-accum → нулевой градиент → в polar_express ноль делится на ~1e-6, NS-итерации взрываются → NaN.
- Это не баг macro-blocks, а существующий баг NorMuon-оптимизатора, который в N=4 проявляется чаще (1280 expert-весов против 352 в N=1).
Внимание на нюанс: я воспроизвёл NaN в standalone-репродукции polar_express, но там оказался мой же баг в репродукции (передавал out позиционно, а не keyword). Точный механизм NaN надо подтвердить заново на настоящем коде. На этом я остановился, когда ты оборвал.

На чём остановились / что дальше
Нужно решить, как лечить NaN. Кандидаты (не реализовано):
1. Guard в polar_express: пропускать/занулять нулевые градиентные матрицы (не делить ноль).
2. Включить --use_aux_loss (load-balancing loss), чтобы router не коллапсировал и все эксперты получали токены.
3. Увеличить capacity_factor (0.5 → 1.25 как дефолт) чтобы больше экспертов получали токены.
4. Проверить — реально ли polar_express NaN на zero-grad, или мой прошлый вывод был из-за ошибочной репродукции.




Итог
Первопричина (не баг macro-blocks, а скрытое ограничение NorMuon):
- generate_standard_param_groups собирает все веса одного shape в одну группу.
- Для N=4 mlp-группа = 2640 матриц [1536, 768] → общий элементный размер 3.11e9 > int32 max (2^31).
- Triton-ядро XXT (в polar_express) индексирует батч int32-страйдами → переполнение → CUDA illegal memory access → коррупция памяти → NaN.
- Для N=1 mlp-группа = 320 матриц (3.77e8) — помещалось, поэтому не проявлялось.
Проверенные гипотезы:
- ✗ capacity_factor (1.25 не помогло)
- ✗ polar_express на zero-grad (реальный Triton-ядро с нулями работает нормально — моя ранняя репродукция была ошибочной)
- ✓ int32-overflow в batched Triton-ядре при >~1820 матриц
Фикс (train_gpt_moe_et.py, generate_standard_param_groups): oversized группы разбиваются на чанки с суммарным элементом ≤ 2^30 (безопасно ниже 2^31).