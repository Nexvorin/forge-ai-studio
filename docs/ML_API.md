# ML API для сервиса Forge

Публичные функции экспортируются из `forge.ml`. Статус проверки см. в ENGINE.md. Управляющий сервис выбирает и проверяет пути. Все входящие пути — локальные объекты `Path`. Возвращаются словари с сериализуемыми JSON-значениями. Путь в ответах — строка. Управление БД, лицензиями, измерением энергии и блокировка чужого GPU находятся у сервиса.

## Настройки и расчёт

- `presets(vocab_size=16384) -> dict[str, dict]` с полями архитектуры для ключей `tiny`, `1M`, `5M`, `10M`, `25M`, `50M`, `70M`, `100M`, `150M`, `250M`, `350M`, `500M`, `1B`.
- `estimate(config, train) -> dict` без загрузки torch. Содержит нормализованные `config`, `train`, целочисленные `parameters`, `trainable`, `tokens_per_step`, `total_tokens`, `weights_bytes`, `gradients_bytes`, `optimizer_bytes`, `activations_bytes`, `buffers_bytes`, `reserve_bytes`, `vram_bytes`, `ram_bytes`, `checkpoint_bytes`, `disk_bytes`, словарь `breakdown` (число параметров по узлам) и список строк `warnings`. Некорректные входные значения дают ValueError на русском.

По умолчанию архитектура `config` имеет вид

```json
{"vocab_size":16384,"layers":2,"width":64,"heads":4,"kv_heads":4,"ffn":176,"context":128,"dropout":0.0,"activation":"swiglu","norm":"rmsnorm","position":"rope","rope_theta":10000.0,"tie_weights":true,"bias":false,"init_std":0.02,"family":"forge","head_dim":0,"window":0,"norm_eps":0.00001,"vocab_padding":0}
```

Допустимы также `gelu`, `layernorm`, `learned`. Если `kv_heads` не задан, берётся `heads`. Если `ffn` не задан, берётся ближайшее вверх кратное 16 от 8/3 ширины для SwiGLU или 4 ширины для GELU. Размер словаря из реального токенизатора обязателен для обучения.

Для совместимости с импортированными весами сохраняются `family`, `norm_eps`, дополнительное число строк матрицы словаря `vocab_padding`, явный размер головы `head_dim` (0 означает ширину, делённую на число голов), ширина скользящего окна `window` (0 означает полный контекст). Дополнительные строки матрицы не участвуют в генерации. Для Gemma используется `geglu`.

Словарь обучения `train` допускает частичное заполнение

```json
{"device":"cpu","precision":"fp32","seed":42,"steps":100,"batch_size":2,"accumulation":1,"lr":0.0006,"weight_decay":0.1,"warmup_steps":0,"schedule":"cosine","clip":1.0,"gradient_checkpointing":false,"eval_interval":20,"eval_batches":4,"save_interval":50,"save_seconds":300,"keep":3,"log_interval":1,"patience":0,"target_loss":0,"max_seconds":0,"max_epochs":0,"max_tokens":0,"prompts":[],"sample_interval":50,"sample_tokens":24,"mode":"pretrain","rank":8,"alpha":16.0,"lora_dropout":0.0,"targets":["q","v"],"threads":2,"train_layers":[],"sequence_length":0,"prefetch":false,"auto_batch":false,"optimizer":"adamw","whole_examples":false}
```

`device` равен `cpu`, `cuda` или `cuda:N`. На GPU доступны `fp32`, `bf16`, `fp16`. На CPU используйте `fp32`. `schedule` равен `linear`, `cosine` или `constant`. Нулевые дополнительные ограничения отключены. `steps` всегда положительное, включает выполненные шаги при возобновлении. `mode` равен `pretrain` (все токены), `sft` (только ответы), `lora` (адаптер, все токены), `lora_sft` (адаптер, только ответы). Адаптер требует `base`. Модули `targets` выбираются из `q,k,v,out,up,gate,down`.

- `train_layers` принимает уникальные номера блоков от 1, остальные параметры замораживаются. В режиме LoRA проекции с адаптерами участвуют только в указанных блоках. Пустой список означает полное обучение или LoRA по всем блокам.
- `qlora` по умолчанию равно `false`. В режимах `lora` и `lora_sft` значение `true` включает хранение замороженных матриц внимания и FFN в NF4 при обучении. Адаптеры остаются обучаемыми. В `estimate(...).nf4` доступны `group_size, matrices, elements, original_bytes, packed_bytes, temporary_bytes` для этих матриц, в остальных режимах поле равно null. Счётчик `weights_bytes` включает сжатые матрицы, прочие веса и адаптеры. Для исходной загрузки и переносимых контрольных точек предусмотрен запас под FP32.
- `sequence_length` от 2 до длины контекста ограничивает окно обучения. Значение 0 использует весь контекст Forge или до 512 токенов при импорте Transformers. Фактическая длина в `estimate(...).sequence_length`.
- `optimizer` равен `adamw` или `sgd` с импульсом 0.9. Опция `prefetch` готовит следующий микробатч в одном фоновом потоке, не меняя сохранённое положение в данных.
- `whole_examples=true` для `sft` или `lora_sft` выбирает целые диалоги по индексу `train.idx` и `val.idx`. Это режим для текстовой дистилляции. Каждый документ должен заканчиваться ответом и помещаться в окно вместе с EOS. Иначе он пропускается с предупреждением и попадает в счётчик `excluded`. В маске остаются только цели ассистента. Учитываются все реплики. Позиции дополнения не входят в фактические `tokens` и `tps`. Лимит токенов планируется по верхней границе с дополнением.

- `objective` принимает `standard` (по умолчанию), `logits`, `topk` или `dpo`. Для последних трёх целей нужны `mode="sft"` либо `mode="lora_sft"`, `whole_examples=true`, кэш `distillation` и исходная копия ученика `base`. При возобновлении укажите `resume` и тот же кэш. Доля перекрёстной энтропии `ce_weight` от 0 до 1 по умолчанию равна 0.5. Коэффициент `dpo_beta` от 0.000001 до 100 по умолчанию равен 0.1.

## Обучение

```python
train(run_dir, config, train, sources, tokenizer_dir, emit, control, *, resume=None, base=None, distillation=None)
benchmark(run_dir, config, train, sources, tokenizer_dir, emit, control, *, base=None, limits=None, distillation=None)
resolve_checkpoint(run_dir, which="last", verify=True)  # -> Path, which = last | best | имя
list_checkpoints(run_dir)                 # список по убыванию шага
describe(checkpoint)                       # -> dict из manifest.json
```

Каталоги токенизатора и данных создаёт `forge.data`. Источники — список `[{"id":"версия набора","path":pack_dir,"weight":1.0}]`. В каталоге лежат `meta.json` с `tokenizer_hash`, `dataset_hash`, числами токенов `train,val,test,train_answers,val_answers,test_answers`, плоские `train.bin,val.bin,test.bin` из uint32 little-endian и маски `train.mask,val.mask,test.mask` из uint8, где 1 на токенах ответа. Валидация необязательна. Если её нет, validation loss возвращается как null. Версия токенизатора проверяется независимо от числа токенов.

`base` — каталог готовой модели/чекпойнта для дообучения с новым оптимизатором и данными. `resume` — каталог полной точки для точного восстановления исходного запуска. Запуск требует неизменных источников, конфигурации и токенизатора. Один эксперимент владеет отдельным `run_dir`. Движок сохраняет версии в `run_dir/checkpoints/<имя>/` и относительные указатели в `run_dir/last.json`, `run_dir/best.json`. Путь актуальной версии берите через `resolve_checkpoint`. При явном выборе версии передавайте путь к соответствующему каталогу. Каждый каталог содержит `manifest.json`, `model.safetensors`, подкаталог `tokenizer/` и при наличии `adapter.safetensors`, `trainer.safetensors`. [Формат новых и старых контрольных точек](CHECKPOINTS.md) описывает порядок чтения версии 0.2. Структура манифеста содержит как минимум `config, train, parameters, trainable, step, tokens, tokenizer_hash, metrics, files`. Контрольные суммы проверяются при загрузке.

Индексы `*.idx` состоят из uint64 little-endian. Одно число на документ задаёт смещение первого токена за его концом. `resolve_checkpoint` по умолчанию проверяет все файлы, в том числе оптимизатор, и ищет исправную версию при потере или повреждении последней либо лучшей. Для имени конкретной версии подмена не выполняется. `verify=False` подходит только для быстрого просмотра каталога.

Коллбэк `control()` возвращает `run|save|pause|stop`, команду save сервис должен сбросить. `emit(event)` получает одно событие

- `{"type":"metric","step":1,"steps":100,"tokens":256,"epoch":0.1,"loss":5.1,"val_loss":null,"perplexity":164.02,"lr":0.0006,"grad_norm":1.1,"tps":520.0,"step_ms":492.3,"elapsed":0.492,"eta":48.7,"peak_vram_bytes":null}`. Значения в примере иллюстрируют только типы полей. Время в секундах кроме явно обозначенных миллисекунд.
- `{"type":"checkpoint","path":"...","step":50,"best":false,"save_seconds":0.1}`.
- `{"type":"sample","step":0,"tokens":0,"elapsed":0,"prompt":"...","text":"...","loss":null,"options":{},"checkpoint":null}`. Если на данном шаге создана точка, `checkpoint` содержит путь. Шаг 0 — до обновления весов.
- `{"type":"warning","message":"..."}`.

Результат `train` содержит `status` (`completed|paused|stopped`), `reason`, `step`, `tokens`, `metrics`, `checkpoint` (последний путь), `best` (путь или null). Результат `benchmark` содержит `tps, steps_per_second, step_ms, peak_vram_bytes, data_ms, save_seconds, batch_size, steps, device, precision`. Нет измерения — возвращается null.

В результатах обучения и измерения также есть фактический объём тензоров весов `resident_weights_bytes` и его часть `nf4_weights_bytes` с упакованными матрицами, масштабами и таблицами NF4. Эти поля не включают активации, буферы RoPE, градиенты, оптимизатор, библиотеки и другой расход процесса.

В `benchmark` включите `train.auto_batch` для оценки максимального микробатча до значения `batch_size` включительно. Лимиты `limits.ram_gb` и `limits.vram_gb` задаются в ГиБ. Алгоритм ищет расчётный размер с запасом 15%, затем реально проверяет его. При исчерпании памяти допускается не более четырёх попыток с уменьшением вдвое. В результате есть `attempts`, `requested_batch_size`, `batch_size`. Для обучения необходимо применить выбранный размер явно.

## Генерация и модели

```python
generate(checkpoint, prompt, options, emit, control)
diagnose(checkpoint, prompt, options)
import_myai(source, dest)       # каталог best.pt + ru.model либо путь к .pt рядом с ru.model
import_model(source, dest)      # каталог Forge либо локальный Transformers
export_model(checkpoint, dest, format="forge", precision="fp32", merge=False, *, emit=None, control=None)
attach_adapter(checkpoint, source, dest, merge=False)
session = Session(checkpoint, options=None)
session.generate(prompt, options=None, emit=None, control=None)
session.diagnose(prompt, options=None)
```

`prompt` — строка или список `[{"role":"system|user|assistant","content":"..."}]`. Словарь `options` по умолчанию

```json
{"device":"cpu","temperature":0.7,"top_p":0.95,"top_k":40,"min_p":0.0,"repetition_penalty":1.1,"max_tokens":64,"seed":42,"chat":true,"stop":[],"adapter":true,"threads":2,"system":"","context":0,"prefix_ids":[]}
```

`temperature=0` выбирает argmax. Движок посылает `{"type":"token","text":"...","token_id":1,"output_tokens":1}` с **полным** текущим текстом для замены в UI. `control()` может прервать генерацию. Результат содержит `text, input_tokens, output_tokens, context, tps, ttft_ms, elapsed, peak_vram_bytes, device, finish_reason, probabilities`. Вероятности первого шага — список из максимум 10 элементов `{"id":1,"piece":"...","probability":0.5,"raw_probability":0.3}`. `diagnose` даёт дополнительно данные об attention и активациях для маленьких моделей. В сравнении следует использовать одинаковые seed и параметры.

Функции обмена принимают пустой или ещё не существующий каталог назначения и возвращают манифест с `path` и `verified`. Экспорт `forge` хранит веса Safetensors, манифест, токенизатор без состояния оптимизатора. `precision` определяет сохраняемый тип. `merge` встраивает адаптер в отдельную копию. Загрузка стороннего кода запрещена.

Для пошаговой генерации передавайте исходный `prompt` и предыдущие `output_ids` как `options.prefix_ids`. Возвращаемые `text` и `output_ids` включают префикс, `prefix_tokens` показывает его длину. Параметр `max_tokens` и результат `output_tokens` относятся к новым токенам. Общий предел — 32 768 токенов ответа в пределах контекста. `probabilities` и `diagnose` учитывают префикс, включая незавершённые байты UTF-8. При выборе EOS этот служебный токен не добавляется к `output_ids`.

Для `format="forge"` доступны `precision="fp32"|"fp16"|"bf16"|"int8"|"int4"`. Два целочисленных формата предназначены для хранения, при загрузке разворачиваются в FP32. Для LoRA в этом случае требуется `merge=true`. В результате есть `quantization` с полями `bits,group_size,scales,vectors,load_dtype,scheme`, а также `packed_bytes`, `compression_ratio`, `probes` и `argmax_matches`. У INT4 возможна заметная потеря качества.

Для `format="gguf"` доступны `precision="fp32"|"fp16"|"int8"|"int4"`, соответствующие F32, F16, Q8_0 и Q4_0. Нужны совместимая архитектура, поддерживаемый llama.cpp токенизатор и установленный конвертер. Результат содержит имя файла `file` внутри `path`, `quantization` как строку, `matrix_types`, `packed_bytes`, `converter_revision`, `verifier`, `probes`, `argmax_matches`, `logprob_max_abs_error` и `tolerance`. В `emit` передаются словари `{stage,done,total}`. Отмена останавливает собственный процесс и удаляет промежуточные файлы. Подробности в [ENGINE.md](ENGINE.md).

Другие форматы экспорта — `pytorch` (state dict, конфигурация и словарь), `transformers` (совместимая архитектура, tokenizer.json, LoRA только с объединением), `adapter` (только LoRA без объединения, файлы Forge adapter.json и adapter.safetensors). `attach_adapter` требует полного совпадения базовых тензоров, конфигурации и токенизатора. Исходный каталог остаётся без изменений. Экспортные проверки возвращают `max_abs_error`, `relative_error` и `tolerance` на контрольной последовательности. При импорте весов без информации об обучении счётчик `tokens` равен null.

Для `format="adapter"` при совместимой архитектуре дополнительно создаются `adapter_config.json` и `adapter_model.safetensors` стандарта PEFT. В результате поле `peft` содержит `available, verified, family, max_abs_error, relative_error, tolerance`. Если соответствующей модели Transformers нет, возвращаются `available=false` и `reason`. Адаптер Forge остаётся доступным.

Если адаптер обучался с `qlora=true`, при подключении через Forge к исходной модели проверяется полное совпадение тензоров после того же округления NF4 в памяти. Оригинальный каталог не меняется. В контрольной точке и при обычном экспорте сохраняются развёрнутые матрицы, уже округлённые до доступных значений NF4. Для равенства результатов PEFT также нужна основа с таким же округлением. При отключении адаптера видна округлённая модель. Для сравнения с неквантованными весами откройте исходную версию отдельно.

Сеанс загружает одну модель для многих последовательных запросов. Для смены параметров `device`, `threads`, `adapter` используйте новый сеанс. Время загрузки доступно в `session.load_seconds`. Диагностика содержит `ids`, `pieces`, `input_tokens`, `truncated`, `hidden_tokens`, `probabilities` и `layers`. У каждого слоя есть номер `layer`, номер головы `head` (0), матрица `attention`, среднее `mean`, среднее квадратическое `rms` и первые 64 значения скрытого вектора последнего токена `activation`. Для карты показываются до 64 последних токенов. `hidden_tokens` сообщает, сколько ранних токенов было учтено за пределами карты. Суммарное внимание к ним возвращается как `prefix_mass` для каждой строки. Реально отброшенные из контекста токены учитываются в `truncated`.

## Кэш дистилляции и обучение предпочтениям

```python
estimate_distillation(teacher, student, sources, settings=None)
prepare_distillation(cache_dir, teacher, student, sources, settings=None, emit=None, control=None)
estimate_dpo(student, pairs, settings=None)
prepare_dpo(cache_dir, student, pairs, settings=None, emit=None, control=None)
```

Все модели здесь задаются каталогами Forge. Ученик может отличаться от учителя глубиной и шириной. Сверяются контрольная сумма токенизатора, специальные токены, размер словаря и дополнительные строки матрицы словаря. При несовместимости можно обучаться на текстах ответов. Кэш с нуля создаётся в отдельном каталоге. Веса ученика и учителя одновременно не требуются.

Настройки расчёта по умолчанию — `{"device":"cpu","threads":1,"sequence_length":0,"max_cache_bytes":0}`. Нулевой лимит отключает отдельную квоту кэша. Для распределений дополнительно допустимы `{"method":"logits","temperature":2.0,"k":32}`. Температура от 0.01 до 100. При `method="topk"` выбирайте 1 ≤ K < размера словаря. Расчёт учитывает только полные диалоги из train. Число строк и число целевых токенов обычно меньше числа всех документов и позиций.

В `pairs` передаётся непустой список словарей вида

```json
{"id":"42","split":"train","approved":true,"messages":[{"role":"user","content":"Сколько будет два плюс два?"}],"chosen":"Четыре.","rejected":"Три."}
```

Идентификаторы уникальны. Префикс допускает начальное сообщение системы и чередование пользователя и ассистента до последнего запроса пользователя включительно. Два ответа должны различаться после токенизации. Повторные и перевёрнутые пары отклоняются. При обучении для DPO передавайте в `sources` те же наборы, что для SFT. Общий префикс каждой пары ищется в train. Совпадение с проверочной или тестовой частью диалогов блокирует запуск. Исключаются обе ветви пары, если хотя бы одна длиннее окна.

Результат расчёта содержит `method, compatible, reason, documents, supervised_tokens, excluded, cache_bytes, cache_data_bytes, sequence_length, vocab_size, temperature, k, teacher_hash, student_hash, tokenizer_hash, peak_ram_bytes, peak_vram_bytes`. Некорректный ввод вызывает ValueError. Поле `compatible=false` с причиной означает известное ограничение, например превышение квоты. Оценки памяти относятся к расчёту целей. Для обучения отдельно вызовите `estimate` с нужным `objective` и тем же `sequence_length`. В `cache_bytes` включён запас 64 КиБ на метаданные. По завершении подготовки добавляются `path, verified, cache_hash, elapsed, files`. Для Top-K есть средняя масса остальных токенов `tail_mass`. При отмене временный каталог убирается.

Для повтора передайте тот же путь `distillation=cache_dir` в `train` или `benchmark`. Если цель оставлена `standard`, метод берётся из кэша. При `sequence_length=0` окно также берётся из кэша. При смене исходных весов или токенизатора кэш следует построить заново. Для распределений фиксируются также наборы данных, порядок и веса смешивания.

| Метод | Содержимое каталога сверх meta.json и meta.sha256 |
| --- | --- |
| logits | rows.bin из троек uint64 с глобальным номером документа и полуинтервалом его целей. В logits.bin матрица float32 размера N × V исходных логитов |
| topk | Такой же rows.bin, indices.bin из N × K идентификаторов uint32, log_probs.bin из N × (K+1) логарифмов вероятностей float32 при выбранной температуре |
| dpo | pairs.bin из четвёрок uint64 с началом двух ветвей, концом второй и длиной префикса, tokens.bin из uint32 обеих полных ветвей, reference.bin из двух float64 на пару с суммами логарифмов вероятностей ответов |

Все числа записаны в little-endian, индексы с нуля. N — число целевых позиций, V — размер словаря. SHA-256 файлов проверяется перед публикацией кэша и перед обучением. Вместе с точкой возобновления хранится идентификатор кэша. Сам кэш нужно сохранить отдельно.

Метрики распределений включают `objective, loss, ce_loss, kl_loss, soft_loss, ce_weight, distill_temperature, k` и для Top-K — `tail_mass`. Для DPO выводятся `objective, loss, pairs, preference_accuracy, reward_margin, chosen_logp, rejected_logp, dpo_beta`. Размер микробатча DPO задаётся в парах. Эпоха рассчитывается по подтверждённым подходящим парам. Поле `perplexity` в обучении DPO пустое. Для всех методов проверка на val вычисляет перекрёстную энтропию по ответам, если подходящая выборка есть.

## Сопоставление вероятностей в Distillation Studio

Вызов `compare_logits(teacher, student, prompt, options=None, control=None)` последовательно загружает два каталога Forge. Параметры по умолчанию — `{"device":"cpu","threads":1,"temperature":1.0,"top_k":10,"chat":false}`. Здесь `top_k` ограничивает число показанных строк, на расчёт метрик не влияет. Температура от 0.01 до 10. Длинный запрос отклоняется без обрезания.

Возвращаются `teacher`, `student`, `temperature`, `aligned`, `warning`, `kl`, `differences`. У каждой стороны есть `rows` из `{id,piece,rank,logit,probability}`, `entropy`, `vocab_size`, `input_ids`, `tokenizer_hash` и список сырых `logits` в порядке ID. Для суммы словарей более 260 000 токенов или слишком большого ответа полные списки возвращаются как null. Каждая строка `differences` показывает `id,piece,teacher,student,delta`, где разность — вероятность учителя минус вероятность ученика. Энтропия и KL выражены в натах. При несовместимости словарей, специальных токенов или токенизированного запроса разности отсутствуют, `aligned=false` и `kl=null`. Это исследование распределения следующего токена без изменения весов.
