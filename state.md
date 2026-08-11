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




TRAIN_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4" VAL_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4" MAX_STEPS=0 TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr CUDA_VISIBLE_DEVICES=7 DISABLE_FP8=1 torchrun --nproc_per_node=1 train_sft_et.py



PO_MODE=1 PO_BETA=0.1 PO_BASE_TAG=d11-et32-instruct-pr LR_PEAK=0.00013 EPOCHS=1 TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr-po-b0.1 PRETRAIN_REPLAY=0 DISABLE_FP8=1 CUDA_VISIBLE_DEVICES=6 .venv/bin/torchrun --nproc_per_node=1 train_sft_et.py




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