# Контракт данных Forge

Внутренний Python API пакета `forge.data`. Параметры файлов и каталогов имеют тип `pathlib.Path`. Вызовы возвращают словарь с JSON-значениями, кроме `load_tokenizer`. Сервис выделяет собственный каталог `out` для каждого результата. Повторно использовать его можно для продолжения той же операции, чужие объекты туда не передаются. Все операции локальные, кроме явных запросов к источникам и отдельно выбранному локальному серверу.

В длительных операциях последние аргументы необязательны. `emit(dict)` получает как минимум `stage: str`, `done: int`, `total: int | None`. `control()` даёт `run`, `save`, `pause` или `stop`. При паузе и остановке выбрасывается `forge.data.Interrupted` со свойством `action`. Ошибка входных данных даёт `ValueError` с текстом для пользователя.

## Документы

- `preview(paths: list[Path], options: dict)` возвращает `{files, bytes, columns: string[], items: Doc[], stats}`. Поле `original` у образца содержит вид до обработки. Счётчики относятся к выборке, а не всему набору.
- `prepare(paths, out, options, emit, control)` создаёт `documents.sqlite3` и `meta.json`. Результат равен метаданным.
- `documents(dataset, query="", offset=0, limit=40, filters=None)` возвращает `{total, offset, items: Doc[]}`. Фильтры `{split: "train"|"val"|"test", language: "ru"|"en"|"other", source: str, kind: "text"|"chat"|"preference", id: int, flagged: bool}`. При `filters.list_sources=true` результат дополнен полями `sources: string[]` (до 300 уникальных источников всех записей версии) и `sources_truncated: bool`.
- `revise(dataset, out, options, emit, control)` создаёт новую версию. Параметры `{edits: [{id, text?, messages?, rejected?}], exclude: int[], find: str, replace: str, ids: int[]}`. Поле `ids` ограничивает групповую замену. Старый набор сохранён.
- `export_dataset(dataset, out, options, emit, control)` возвращает `{file, count, bytes, sha256}`. Параметры `{format: "jsonl"|"txt"|"csv"|"parquet", ids: int[], split: "train"|"val"|"test"}`. Если не выбраны документы и раздел, экспортируется весь набор. `file` является именем файла внутри `out`.

`Doc` содержит `{id, text, kind, messages: [{role, content}], rejected: str|null, source, position, language, chars, words, flags: string[], split}`. В списке текст ограничивается для быстрого просмотра. Фильтр `id` возвращает весь документ. Диалоги редактируются через `messages`, роли `system/user/assistant`.

Метаданные набора `{count, chars, words, train, val, test, chats, preferences, languages, dataset_hash, files, bytes, stats, options}`. В этом объекте `train, val, test` считаются в документах. Объект `stats` содержит `{seen, accepted, duplicates, near_duplicates, filtered, flagged}`. Хеш набора зависит от содержимого и разбиения. Явные `split` строк, разделы JSON и разделы предыдущей версии сохраняются. При конфликте групп между выборками операция отклоняется.

При отсутствии настроек импорта используются следующие значения.

```json
{
  "encoding": "auto", "normalize": "NFC", "clean": true, "html": true,
  "dedup": true, "near_dedup": true, "remove_repeated_lines": false,
  "min_chars": 1, "quality": false, "language": "all", "privacy": "flag",
  "split": "document", "val_pct": 5, "test_pct": 5, "seed": 42,
  "mapping": {}, "sample": 8
}
```

`normalize` допускает `none`, `NFC` и `NFKC`. `language` допускает `all`, `ru` и `en`. `privacy` допускает `flag`, `mask`, `drop` и `off`. Для обычных текстовых файлов `split` принимает `document`, `line` или `paragraph`. Указание любой из колонок `mapping: {text, question, answer, system, messages, role, content, chosen, rejected}` переопределяет автоматическое распознавание. Значение поля является именем столбца в исходном файле.

## Токенизаторы и наборы для обучения

- `train_tokenizer(dataset, out, options, emit, control)` обучает на `train`. Параметры `{algorithm: "byte_bpe"|"bpe"|"unigram"|"wordpiece"|"sentencepiece", vocab_size: 4096, normalize: "none"|"NFC"|"NFKC", min_frequency: 2, special_tokens: string[], sample_chars: 20000000}`. Фактический словарь может быть меньше целевого. Базовые символы `<unk>`, `<bos>`, `<eos>`, `<user>`, `<bot>`, `<nl>` фиксированы.
- `import_tokenizer(source, out)` принимает путь к JSON Tokenizers или SentencePiece .model либо каталог. Переносит в `out/tokenizer.json` или `out/tokenizer.model` и создаёт `meta.json`. Для существующей MyAI допустим файл `ru.model`.
- Обе функции возвращают `{kind: "tokenizers"|"sentencepiece", algorithm, vocab_size, fingerprint, eos_id, bos_id, user_id, bot_id, nl_id}`. Идентификаторы кроме EOS могут быть `null`. `fingerprint` равен SHA-256 файла токенизатора.
- `inspect_tokenizer(tokenizer, text)` возвращает `{ids: int[], pieces: string[], display_pieces: string[], decoded: str, reversible: bool, count, chars, chars_per_token, vocab_size, fingerprint}`.
- `load_tokenizer(tokenizer)` даёт кодек с атрибутами из метаданных и методами `encode(text)->list[int]`, `decode(ids)->str`, `piece(id)->str`. Вызовы не добавляют BOS и EOS.
- `codec.encode_chat(messages, add_generation_prompt=False)` возвращает `(list[int],bytes)`. При генерации включите этот параметр для незакрытой роли ассистента. Для словаря с парой `<|im_start|>` и `<|im_end|>` используется фиксированный ChatML (`chatml=true, im_start_id, eos_id`), для остальных — маркеры ролей MyAI или подписи ролей. У обычных документов завершающий токен `text_eos_id` может отличаться от конца реплики. Инструкции из внешних шаблонов не исполняются.
- `tokenize(dataset, tokenizer, out, options, emit, control)` принимает `options={}`. Результат и `out/meta.json` содержат `{tokenizer_hash, dataset_hash, vocab_size, dtype: "uint32", train, val, test, train_answers, val_answers, test_answers}`. Счётчики в токенах. Файлы `train.bin`, `val.bin`, `test.bin` содержат плоские uint32 little-endian. Соседние `*.mask` содержат uint8 по одному на токен. Единица помечает токен ответа ассистента, включая его EOS. При сдвиге цели вправо сдвигать и маску. Обычные тексты имеют нулевую маску. В соседних `*.idx` хранятся концы документов в токенах, по одному целому `uint64` little-endian на документ. При длинах 4 и 7 значения будут 4 и 11. Поля `train_documents`, `val_documents`, `test_documents` дают число документов, `sha256` содержит контрольные суммы всех девяти файлов.

## База знаний

- `build_index(dataset, out, options, emit, control)` принимает `{chunk_size: 800, overlap: 100, mode: "hybrid"|"text"|"vector", embedding_model?: Path, exclude?: int[]}` в символах. Возвращает `{chunks, documents, dataset_hash, chunk_size, overlap, mode, embedding}`. Повторная сборка в новый каталог заменяет индекс без изменения исходных материалов.
- `retrieve(index, query, options)` принимает `{limit: 5, source?: str, mode?: "hybrid"|"text"|"vector", rerank?: bool}`. Возвращает `{items: [{id, doc_id, source, position, start, end, text, score}], mode}`. `start` и `end` указывают на символы документа.

## Внешние источники

- `search(query, options, generate=None)` возвращает `{items: Source[], terms: string[], warnings: string[]}`. Параметры `{provider: "hf"|"models"|"github"|"wikipedia"|"wikibooks"|"dumps"|"url", language?: str, license?: str, format?: str, limit?: int, min_examples?: int, min_bytes?: int, max_bytes?: int, updated_from?: "YYYY-MM-DD", streaming?: bool, max_duplicates?: float, min_nonempty?: float, intelligent?: bool, model?: str}`. Без указания provider ищет публичные датасеты Hugging Face. Прямая ссылка передаётся как запрос при `provider=url`. Фильтры долей от 0 до 1 сравнивают только образцы первых трёх датасетов HF. При `intelligent=true` функция `generate` формирует до трёх безопасных поисковых терминов.
- `Source` содержит `{provider, id, name, url, description, license, language, updated, bytes, formats: string[]}`. Неизвестные поля имеют значение `null`. В `source_info(source)` передавать объект Source. Результат расширяет Source полями `{files: [{path, url, bytes, sha256}], samples: string[], warnings: string[]}`.
- `download(source, out, options, emit, control)` принимает объект из `source_info` и `{files: string[], license_confirmed: true, max_bytes: int, rate_kbps?: int, parallel?: 1|2|3}`. В `files` передаются выбранные `path`, никогда не выбирать автоматически всё. Результат `{files: [{path, bytes, sha256}], bytes}`. Возвращённые пути относительны к `out`. Отчёт о ходе загрузки дополнен `bytes_per_sec` и `eta` при наличии измерений. `rate_kbps` измеряется в КиБ/с. Сервис вызывает `validate_download(source,options)` до записи задания. Возвращается выбранная часть карточки без образцов. `verified` в результате файла истинно только при совпадении SHA-256 с контрольной суммой поставщика.

## Синтетика и ручная проверка

- `synthesize(dataset,out,options,generate,emit,control)` вызывает доверенную функцию `generate(messages, options) -> str` только для документов обучающей части. Параметры `{model,license_confirmed:true,mode:"qa"|"dialogue"|"exercise"|"rewrite"|"explain",limit:1..200,ids?:int[],seed?:int,temperature?:number,max_tokens?:int,template?:str,verify?:bool,source_chars?:int}`. Текст подставляется в `{text}`, иначе добавляется в конец шаблона. Успешные генерации сохраняются перед обработкой следующего документа.
- Новая версия имеет `synthetic=true`, `review_required=true`, `generator` и `origin` у каждого документа. В `origin` записаны модель, шаблон, параметры, дата, `source_id`, `source_position`, хеш набора и символьный диапазон `start/end`. `verification` при наличии является дополнительной оценкой той же моделью. Это не независимая проверка.
- `revise(dataset,out,{"approve":[id,...]},emit,control)` формирует отдельный подтверждённый набор только из перечисленных примеров. Оригинал не меняется. Промежуточные правки без одобрения не снимают флаг проверки. Обучение словаря, упаковка и построение индекса запрещены до одобрения. Обмен синтетическими примерами поддерживается через JSONL или Parquet с сохранением происхождения. При повторном импорте требуется ручная проверка.



## Проверка дистилляции

- `from forge.data.review import Reviewer, parse_candidate, assess_answer, arithmetic`.
- `parse_candidate(raw, question=None)` принимает строгий JSON, словарь вопроса и ответа, массив реплик или одно сообщение ассистента в формате OpenAI. Строка без JSON допускается с известным `question`. Возвращает `{question,answer,messages,finish_reason?}`. Поля вопроса и ответа соответствуют последней паре диалога. Ошибка структуры вызывает `ValueError`.
- `Reviewer(tokenizer, context, heldout=(), *, min_tokens=1, max_tokens=None, language=None, embedding_model=None)` принимает путь или кодек ученика. В `heldout` допустимы строки, объекты `{prompt,expected}` либо `{question,answer}`. Опциональная модель эмбеддингов использует тот же локальный путь BERT, что и индекс документов.
- `reviewer.check(candidate, existing=(), *, alternative=False)` проверяет один вариант. `candidate` содержит `question, answer` или `messages` и необязательные `finish_reason, expected, language, constraints, source_text, fragment_id, citations, quote`. Эталон, исходный фрагмент, ограничения и причину завершения задаёт управляющий сервис. Поля из ответа учителя для этой цели не используются.
- Только если вопрос побайтно совпадает с уже прошедшим проверку вариантом того же задания, координатор может передать `alternative=True`. Тогда пропускается сравнение с принятыми вопросами, ключи `checks.unique` и `semantic_similarity` отсутствуют. Контрольные задания и другие ограничения проверяются всегда.
- Результат `{eligible,review_required,status,reasons,flags,checks,student_tokens,prompt_tokens,answer_tokens,response_tokens,context,duplicate,duplicate_kind,leakage,correct,verified}`. Возможные статусы `rejected`, `review`, `passed`. При ошибке разбора доступны причины и нулевые основные счётчики. `eligible=false` блокирует обучение даже после ручного принятия. `eligible=true, review_required=true` допускает только ручное подтверждение. `checks` содержит отдельные булевы результаты. `correct` относится только к объективным условиям и равно `null` при их отсутствии. `verified` для итоговой проверки требует арифметику или эталон и отсутствие других замечаний.
- `student_tokens` включает все реплики и служебные маркеры. `answer_tokens` равно числу позиций SFT с маской 1, включая EOS после каждого ответа. `response_tokens` исключает эти EOS. Текст не обрезается.
- Проверка не меняет список принятых. Передавайте уже отобранные примеры по одному через `reviewer.add(candidate)` после выбора лучшего варианта вопроса. Передача `existing` создаёт разовый индекс без изменения основного списка. Не добавляйте в индекс варианты одного вопроса до завершения их сравнения.
- `assess_answer(candidate)` возвращает `{correct,verified,checks,flags,reasons}` без токенизации. В `constraints` допустимы `min_words,max_words,exact_words`, аналогичные ограничения для `chars,lines`, также `contains,must_include,must_not_include,forbidden,starts_with,ends_with,format,json_keys,unit,expression`. Форматы `text,number,json,python,code`. Условия `min_tokens,max_tokens,must_cite,language` проверяет полный Reviewer.
- `arithmetic(expression)` работает с точными рациональными числами, операциями сложения, вычитания, умножения, деления, скобками и целыми степенями от −8 до 8. Строка до 160 символов, дерево до 64 узлов. Выполнение Python-кода отсутствует. Для программных примеров доступен лишь синтаксический разбор. Успешный разбор не означает, что программа верна.



## Учебные фрагменты и контрольные вопросы

- `forge.data.passages(dataset: Path, limit: int, max_chars: int, seed: int, query: str="")` возвращает до 5 000 фрагментов из обработанных, уже проверенных документов `train`. Размер фрагмента от 32 до 32 768 символов. Слишком длинное предложение пропускается без обрезки. Функция может вернуть меньше заданного числа и даже пустой список.
- Структура фрагмента `{text, doc_id, source, position, start, end, chapter, definitions, facts, formulas}`. Индексы `start:end` указывают на исходный текст обработанного документа в символах. `position` у PDF соответствует номеру страницы. `chapter` равно распознанному заголовку либо `null`. Последние три поля являются списками строк с эвристическими подсказками. Определения выявляются по оборотам речи, формулы по обозначениям, факты по числам и маркерам утверждения. Достоверность этих сведений отдельно проверяет человек.
- Приоритет получают разные документы. При поиске используется совпадение начал слов, при равенстве — псевдослучайный порядок с указанным seed. Для небольших выборок без поиска в большом корпусе берётся ограниченная подвыборка идентификаторов.
- `forge.data.heldout_cases(seed, count=24)` возвращает от 1 до 264 самостоятельных контрольных заданий вида `{prompt, category, expected, constraints, language}`. Названия категорий доступны в `forge.data.CATEGORIES`. На каждые 11 заданий приходится по одному из каждой категории.
- Для диагностики и итоговой проверки создайте один набор `heldout_cases(seed, n + final_n)`, первые `n` вопросов оставьте для диагностики, остальные изолируйте для финального сравнения. При разных seed возможны совпадения шаблонов. Ни вопросы, ни ответы не включаются в программу генерации. Весь контрольный набор передаётся только проверяющему модулю для фильтрации пересечений.

## Отдельные тесты Python

- `from forge.data.sandbox import availability, check_python`. Автоматическая проверка Reviewer не запускает код. Инструкция по установке лежит в [DATA.md](DATA.md).
- `availability()` возвращает `{available, message}` после сверки локальных зависимостей.
- `check_python(code: str, function: str, tests: list[dict], *, confirmed: bool=False)` требует явного подтверждения текущего примера и тестов. Отображайте их перед каждым запуском. Любые изменения требуют повторного подтверждения. Ограничьте тело запроса до 256 КиБ. Выполняйте функцию вне цикла событий сервера.
- В `code` разрешена одна простая функция Python до 4096 байт UTF-8. Допустимо обрамление Markdown. В `function` передаётся её имя. Поддерживаются 1–8 тестов `{"args":[1,2],"expected":3}` с 0–8 аргументами, небольшими числами, строками, булевыми значениями, null и списками глубиной до двух уровней. Сравнение строгое по `ascii(result)`, без допуска для дробных чисел. Ожидаемые ответы не передаются гостевой программе.
- Результат `{status, executed, review_required, passed, total, message, cases:[{index, passed}]}`. Индексация с 1. Коды `passed` и `failed` отражают только выбранные тесты. Остальные коды — `unconfirmed`, `unsupported`, `unavailable`, `busy`, `limit`, `error`. При прерывании проверены только случаи из `cases`. Флаг `executed` при внешнем таймауте означает, что был запущен работник. Только `passed` снимает требование перепроверить тесты. Решение об одобрении всего урока остаётся отдельным действием.

## Дополнения к работе с корпусом

- `preview` дополнительно возвращает `formats: string[]`, `suggestions: string[]` и `warnings: string[]`. Форматы перечисляются по расширениям файлов. Подсказки основаны на правилах и просмотренных записях.
- `inspect_document(dataset, document_id, tokenizer)` возвращает `{kind, count, answer_tokens, prompt_tokens}` по целой записи. Число `count` соответствует длине в упаковке. У обычного текста два вспомогательных счётчика равны нулю.
- `tokenize` дополнительно возвращает `train_unique`, `val_unique`, `test_unique`. Это точные количества различных ID в каждом потоке с учётом маркеров.
- `search` для HF Datasets принимает `options.data_type` со значениями `text`, `dialogue`, `qa`, `code` или `preference`. В поле `Source.data_types` перечислены соответствующие признаки карточки. Совпадение определяется по полям, меткам и названию.
- `preference_pairs(dataset, approved_ids)` принимает непустой список подтверждённых ID документов без повторов. Возвращаются пары `{id: str, messages, chosen: str, rejected: str, approved: true}` в указанном порядке. В `messages` содержится общий префикс вплоть до последнего вопроса. Разрешены только одобренные версии, раздел train и разные ответы на одинаковую историю. Ограничения составляют 20 000 идентификаторов и 16 МиБ суммарно на вызов. Пустой список не означает разрешение на все записи.
- Повторный вызов `download` или `export_dataset` с тем же заданием и уже готовым результатом проверяет размеры и SHA-256 файлов перед возвратом метаданных. Это позволяет восстановить регистрацию после обрыва службы.
