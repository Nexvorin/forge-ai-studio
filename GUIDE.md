# Forge AI Studio 0.6.0

## Русский

### Первый запуск

1. Для Windows x64 нужны системные библиотеки [Microsoft Visual C++ x64](https://learn.microsoft.com/ru-ru/cpp/windows/latest-supported-vc-redist?view=msvc-170). Установщик работает с обычными правами. Оставьте 3 ГиБ свободного места для базовой установки. Для необязательной CUDA 13.2 на совместимой NVIDIA добавьте 10 ГиБ. Данные, веса, кеш и контрольные точки занимают место сверх этого объёма.
2. Установщик не подписан сертификатом Windows. Сравните SHA-256 с перечнем из доверенного источника. Оставьте защиту Windows включённой. Выберите язык и новую локальную папку с путём до 88 символов. Существующую версию сохраните.
3. Мастер проверяет десять архивов общим объёмом около 390 МБ. Для CUDA нужны ещё примерно 2,26 ГБ. Можно заранее положить файлы с исходными именами в `Forge-Packages` рядом с установщиком. Ключ `/OFFLINE` запрещает догрузку. При ошибке проверьте свободное место, имя файла, знак `+` в имени PyTorch и контрольные суммы. Новая попытка доступна после устранения причины. Драйверы Forge не меняет.
4. Запустите `Forge AI Studio.exe` и откройте «Конструктор» → «Академия». Первые шесть уроков работают на CPU. В конце у вас будет сеть, которая выбирает цвет бирки по городу. Можно закрыть проект, вернуться через «Проекты» и проверить новые примеры.
5. Если хотите пройти тот же путь без уроков, в конструкторе выберите «Бирки отправлений» → «Начать на CPU». Проверьте разделение 180 синтетических примеров. Создайте и примените словарь, проверьте сеть и запустите обучение. Сравните результаты разных эпох на одном примере и сохраните экспорт. Для прежних маршрутов, включая чат, книги и медиа, открыт «Мастер обучения».

### Как настроить и повторить запуск

В обычном режиме выберите задачу, данные, устройство и бюджет. В расширенном откройте схему, графики и настройки. Переключение режима сохраняет ваши параметры.

- **Собственная сеть.** Начните с пустой архитектуры, шаблона или рецепта. Добавьте эмбеддинг, блок Transformer и выход словаря. В инспекторе посмотрите формы, размер и потребление памяти. Если ширина 32, выберите число голов, на которое 32 делится без остатка, например 4. В таблице перемещайтесь стрелками и клавишами Home и End. Ctrl+S сохраняет, Ctrl+Z и Ctrl+Y отменяют и возвращают правку, Ctrl+B сворачивает боковую панель.
- **Словарь.** Для первого опыта используйте ByteLevel BPE. Сравнивайте длину и обратное преобразование одной фразы, включая кириллицу. Словарь учится только на тренировочной части. Другие ID токенов меняют смысл эмбеддингов. Для смены словаря сохраните копию без весов.
- **Память.** При нехватке RAM или VRAM уменьшите пакет. Чтобы сохранить число примеров между шагами, увеличьте накопление. Длинное окно увеличивает объём активаций. В мастере языковых моделей пресет 2000M со словарём 16 384 содержит 1 999 813 120 параметров. Исторический 2B содержит 2 023 897 600. Для уменьшенной копии понадобится новое обучение. Оценка крупной схемы по формам не подтверждает возможность её запуска. На этом ПК для 30B одни только двухбайтовые веса требуют более 60 ГБ.
- **Повтор.** Сохраните проект и папку экспорта. В конструкторе откройте `experiment.json`, чтобы проверить совпадение данных, словаря и исходных весов. Для переноса одной схемы служит `recipe.json`. Для продолжения прерванного обучения нужна полная контрольная точка с состоянием оптимизатора.

### Проверка деталей по фотографиям

1. Выберите «Описать задачу». Укажите снимок на входе, ожидаемый класс, объём данных, устройство и время. Проверьте предложенный план. Встроенный пример содержит 80 виртуальных втулок в двух ракурсах. Разметьте четыре детали и проверьте другие. Это учебная классификация всего снимка без координат дефекта.
2. Для своих данных сфотографируйте разные детали при нескольких вариантах освещения и фона. Сохраните все виды одного предмета вместе, например `P017__1.jpg` и `P017__2.jpg`. Используйте разные ID для разных деталей. Отложите новую партию для независимой проверки. Исключите спорные примеры и снимки с посторонними личными данными. Убедитесь, что класс нельзя угадать по фону или подписи.
3. Проверьте разделение по деталям. Для редких дефектов следите за полнотой и отдельно за пропусками. Задайте пределы AutoML и запустите сравнение. Для выбора используйте валидацию. В матрице на вкладке «Валидация» установите порог и нажмите «Применить порог». Выбор действует при проверке снимка и сборке приложения для этой версии модели, пока открыт проект. Сборка сохраняет порог. Затем перейдите на вкладку «Тест». В матрице проверьте строку «Дефект» и столбец «Годно». Низкая уверенность требует ручного решения. Если меняете порог по итогам теста, проверьте его на ещё одной независимой выборке.
4. В экспорте выберите «Создать приложение». Для первой проверки задайте CPU, язык и папку. Проверьте право передачи каждого компонента. После сборки запустите `Inspect.exe` и выберите новый файл или папку. Результаты можно выгрузить в CSV. Проверьте ошибки и случаи «не уверен» вручную. Этот пример подходит для экспериментов, промышленная проверка не проводилась.

### Подготовка данных

Поиск выводит кандидатов. До загрузки проверьте источник, размер и условия. Для выделения текста установите расширение из `resources\studio\browser\selection` по приложенной инструкции. Сохраните выделение в файл и импортируйте его. Проверьте адрес и права. Используйте только страницы, которые можно обрабатывать. После чтения просмотрите очистку, исключите неподходящие строки и проверьте группы дублей. Публикация текста в интернете сама по себе не даёт разрешения на обучение.

Для первичного обучения нужны тексты. Для SFT нужны задания с желаемым ответом. Для предпочтений нужны принятый и отклонённый ответы. Для дистилляции подготовьте задания и независимые эталоны. Для часто обновляемых фактов попробуйте поиск по документам. Сохраните снимок перед обновлением источников. Можно обновить подборку и сравнить изменения.

### Помощник и модели

Попробуйте на проекте «Бирки отправлений». Выберите «Выполнить план». Пример задания для клиента с MCP — «На копии проекта сравни два варианта за 10 минут. Покажи план. После подтверждения выбери лучший по валидации, проверь на закрытой выборке и сохрани отдельно». Если у клиента есть доступ к платной модели, проверьте его собственные настройки до обращения. Для автономной работы выберите встроенный план в Studio.

Программа показывает затрагиваемые версии и локальные файлы. Нажатие кнопки согласия запускает все указанные шаги. После обрыва сначала проверьте «Историю» и очередь. При изменении проекта запросите новый план. Внешнему клиенту видны метрики и краткая структура. Ввод ключей, выбор файлов, права на данные и подтверждение расходов остаются у вас. Урок можно пройти на CPU.

Откройте «Помощник» в проекте. Сначала выберите «Советник». Для подключения по MCP используйте показанный блок конфигурации Codex или Claude Code только в доверенном клиенте на этом ПК. Сохраните прежний файл конфигурации. Чтобы отключить доступ, завершите сеанс в Studio и уберите добавленную запись. Разрешение ограничено проектом и временем сеанса. Для нового сеанса используйте новую конфигурацию. Перед выполнением проверьте список действий, файлы и лимиты. Отключение отзывает доступ. Для остановки уже запущенной задачи используйте паузу в окне или очередь.

Модель в Forge подключается отдельно. Используйте локальный совместимый сервер или собственный API с явным разрешением. Подписка на чат не подтверждает оплату API. Проверьте модель, адрес, доступность инструментов, объём отправляемых сведений и цены. Пока не разрешили передачу, оставьте вызовы выключенными. Отправленный запрос может быть оплачен даже после остановки. Не повторяйте запрос с неизвестным результатом до проверки у поставщика. Ключи хранит защищённый профиль текущей учётной записи Windows.

Профили агента, учителя и оценщика независимы. Облачные профили помощника исключены из учебной цепочки. Для локального учителя проверьте условия модели, допустимую цель и наличие вероятностей. При разных словарях переносите текст. Проверьте ответы, исправьте или исключите ошибки и подтвердите выборку. Обучение идёт на копии ученика. Сравните учителя и обе версии ученика на новых заданиях. При структурированном ответе проверяйте формат и значения полей отдельно.

### Передача результата

В мастере после генерации ролика выберите «К экспорту» и «Результат · MP4». Галочка отмечает, что будет сохранено. Нажмите «Экспорт», затем «Открыть папку». Чтобы получить второй файл, нажмите «Сохранить ещё одну копию». Мастер запишет тот же ролик в новую папку. Для переноса весов этой сети отдельно выберите «Модель · Safetensors».

Приложение для фото, чат и локальный API поставляются папками с EXE и ресурсами. Скопируйте папку целиком вместе с уведомлениями о компонентах. Для запуска на Windows x64 проверьте системные библиотеки. Для запуска не требуется установка Studio. GPU в таком приложении использует совместимый OpenCL для части операций. При отсутствии поддержки используйте CPU. Для API откройте инструкцию и пример клиента в папке. Оставьте адрес локальным и не публикуйте токен. У проекта Telegram есть исходный код и локальная проверка без отправки сообщений. Для настоящего бота понадобятся сеть, секрет из переменной окружения и список разрешённых пользователей.

Право распространять сторонние веса, словари и материалы нужно проверять отдельно. При ограничениях выберите вариант без них. Получатель должен законно получить точную версию и сверить контрольные суммы по инструкции. Такой пакет требует настройки перед первым запуском.

### Задачи и ресурсы

Все инструменты доступны сразу. В очередь можно добавить несколько обучений. Они запускаются по очереди, чтобы не конкурировать за память. Поддерживаемый контекст зависит от архитектуры и движка. Для крупных схем конструктор показывает расчёт форм. Подходящий декодер можно перенести в мастер обучения или создать уменьшенную копию.
### Оформление и эффекты

Наведите указатель на карточку главной страницы. Обратите внимание на движение звуковой волны в распознавании речи, очистку сигнала в шумоподавлении и смену кадров в видео. В настройках можно уменьшить движение.

Откройте настройки оформления. Доступны 11 готовых тем, предпросмотр, собственная палитра и настройка фона. Среди новых тем есть Cosmic Violet, Midnight Blue, Crimson, Emerald и Titanium. Выберите один из четырёх профилей эффектов — максимальное качество, сбалансированный, экономичный или минимальные эффекты. Интенсивность свечения и движение частиц можно подстроить отдельно. При обучении или генерации экономия ресурсов уменьшает нагрузку от оформления.

### Почему действие недоступно

- Если нет места, остановите лишние задачи, выберите меньший пакет данных или более короткое окно. Перед обучением проверьте «Оборудование» и «Хранилище». Для CUDA закройте студию и снова откройте установщик этой же версии. Выберите CUDA и папку установленной программы. При проблемах с драйвером используйте CPU, если режим это допускает.
- Мастер сохраняет промежуточные результаты внутри библиотеки. В очереди можно приостановить поддерживаемое обучение и продолжить с целой контрольной точки. После сбоя изучите журнал. Перед передачей диагностики проверьте, что в ней нет личных данных.
- Для изображений откройте пример Horizon и добавьте готовую модель из комплекта. При одинаковом seed сравните подсказки из словаря модели. Для речи показаны отдельные английские цифры. Синтез на русском требует локальную `vosk-model-tts-ru-0.7-multi`. Vosk уже обучена. Профиль меняет спектр и скорость. Используйте записи с разрешения владельца голоса. Пример видео прогнозирует короткое движение по первому кадру и метке.
- В «Настройки» → «Интерфейс» выберите тему. Эффекты можно отключить. Экономия видеопамяти интерфейса применяется после перезапуска, отрисовка на CPU может повысить его нагрузку. Во время вычислений декоративное движение ограничивается автоматически.

### Библиотека и откат

Завершите задачи и сделайте резервную копию всей папки с `studio.sqlite3`. В «Хранилище» → «Импорт библиотеки» выберите исходную библиотеку 0.2.0, 0.3.0, 0.4.0 или 0.5.0 и новую папку назначения. Проверьте план и размер, затем подтвердите копирование. Переносится отдельная копия, без слияния с текущими проектами. Проверьте модели, словари и приостановленные запуски после переключения. Для возврата используйте предыдущую библиотеку в «Хранилище» или откройте прежнюю программу с её оригиналом. Не открывайте новый формат в старой программе.

Библиотека обычной установки по умолчанию находится в `%LOCALAPPDATA%\ForgeAIStudio\0.6\stable\Data\Experiments\ForgeStudio`. Текущий путь показан в «Хранилище». Перед удалением закройте приложение и запустите `Uninstall.exe` в его папке. Удаляются проверенные файлы установки. Проекты, настройки, изменённые файлы и кеш сохраняются.

### Лицензия, сеть и обновления

Программа работает локально без регистрации. Условия использования приведены в программе рядом с исполняемым файлом в `FORGE-LICENSE.txt` и `FORGE-THIRD-PARTY.txt`.

Интерфейс обращается к службе на этом ПК. Поиск в каталогах передаёт поисковый запрос источнику. Загрузка компонентов и моделей обращается к указанным поставщикам, включая GitHub, PyTorch, PyPI и Hugging Face. Для автономной работы выберите локальные файлы и пропустите поиск и загрузки. Дополнительный локальный сервер моделей получает выбранные запросы и фрагменты источников при обращении к нему. Проверьте его собственную политику сети или оставьте его неиспользуемым. Камера нужна только для запрошенного предпросмотра. Список архивов установщика находится в `resources\studio\upstream.json` и `cuda.json`.

Обновление запускает пользователь. В разделе обновлений выберите подписанный файл `.forge-update` рядом с соответствующим установщиком. Сверьте версию, размер и изменения. Можно отложить установку. Для продолжения завершите задачи, сохраните копию библиотеки и выберите отдельную папку. Автоматической установки нет. Подпись пакета служит для проверки обновлений внутри Studio. Установщик не подписан сертификатом Windows.

## English

### First launch

1. Use Windows x64 with the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170). Setup runs under a standard account. Allow 3 GiB of free space for the base installation. Optional CUDA 13.2 on compatible NVIDIA hardware requires another 10 GiB of headroom. Allow additional space for data, weights, caches and checkpoints.
2. Setup has no Windows publisher signature. Check its SHA-256 against a list obtained from a trusted source. Keep Windows security enabled. Choose your language and an empty local folder with a path up to 88 characters. Keep your previous installation.
3. Setup verifies ten archives totaling about 390 MB. CUDA requires roughly 2.26 GB more. For offline installation place the files with their original names in `Forge-Packages` next to setup. The `/OFFLINE` option prevents downloads. If verification fails, check space, filenames, the `+` in the PyTorch wheel name and the hashes before retrying. Forge leaves drivers unchanged.
4. Open `Forge AI Studio.exe` and choose Builder → Academy. The first six lessons run on CPU. Train a small network to predict a parcel label colour from a city. Leave the project, reopen it in Projects and try another example.
5. For the same task outside a lesson, open Builder → Parcel labels → Start on CPU. Review the split of 180 synthetic samples. Build and apply a vocabulary, check the network and start training. Compare epochs on the same input and export your result. The training wizard also covers earlier workflows including chat, documents and media.

### Set up and repeat a run

In Basic mode choose your goal, data, device and budget. Use Advanced to edit the graph, inspect charts and set individual values. Switching mode retains your settings.

- **Build a network.** Start with a blank graph, a template or a recipe. Insert an embedding, a Transformer block and a vocabulary head. Inspect shapes, parameter counts and memory. For width 32 use a head count that divides 32 evenly, such as 4. In table view use the arrow keys, Home and End. Ctrl+S saves, Ctrl+Z undoes, Ctrl+Y redoes and Ctrl+B toggles the sidebar.
- **Vocabulary.** Try ByteLevel BPE first. Compare sequence length and round trips on the same input, including Cyrillic. Vocabulary training uses only the training split. Different token IDs change the meaning of embeddings. To replace a vocabulary, save a copy without weights.
- **Memory.** If RAM or VRAM is tight, reduce batch size. Increase gradient accumulation to keep the effective batch size. A longer context increases the size of activations. The language model wizard's 2000M preset with vocabulary size 16,384 has 1,999,813,120 parameters. The historical 2B setup has 2,023,897,600. A smaller copy requires new training. Shape estimates alone cannot establish that a run will fit. The 30B preset requires over 60 GB for two-byte weights alone.
- **Repeat a run.** Retain the project and export folder. Open `experiment.json` in Builder to verify the dataset, vocabulary and starting weights. Use `recipe.json` for the network alone. Resuming interrupted training requires a full checkpoint with optimizer state.

### Inspect parts from photographs

1. Choose Describe task. Describe the input photo, expected label, available examples, device and time. Review the proposed plan. The demo has two views of each of 80 simulated bushings. Label four parts and review the rest. The exercise assigns a label to the whole image. Defect locations would require separate annotations.
2. To create your own set, photograph different parts in varied light and against different backgrounds. Keep views of one item together, for example `P017__1.jpg` and `P017__2.jpg`. Use a new ID for each distinct part. Reserve a new production batch for an independent test. Remove ambiguous images and unrelated personal information. Ensure that the background or label does not give away the class.
3. Check that the split is by part. For rare defects, track recall and missed defects. Set AutoML limits and compare candidates on validation. On the Validation tab of the confusion matrix, set the cutoff and choose Apply cutoff. It applies to photo checks and app export for this model version while the project is open. The exported app retains the value. Then switch to Test. Find the Defect row and Pass column in the confusion matrix. Review low-confidence results manually. If you change the threshold based on this test, evaluate it on a fresh set.
4. Choose Build an app in Export. First select CPU, the language and a folder. Check redistribution rights for each component. After the build, launch `Inspect.exe` and choose a new file or folder. Save a CSV and check mistakes and uncertain predictions manually. This demo has not been validated for industrial inspection.

### Prepare data

Search returns candidates. Check the source, size and terms before downloading. For selected text, install the extension in `resources\studio\browser\selection` by following its instructions. Save the selection to a file, import it and check the URL and rights. Only process pages you may use. Review the cleaning preview, exclude unwanted rows and inspect duplicate groups. Public access alone does not grant training rights.

Pretraining needs texts. SFT needs prompts and desired responses. Preference training uses chosen and rejected answers. For distillation, supply tasks and independent references. Try document search for facts that change often. Keep a snapshot before refreshing sources. You can refresh a collection and show changes.

### Assistant and models

Try the parcel label project. Choose Execute plan. A request to an MCP client might say, “Compare two variants on a copy in ten minutes. Show me the plan. After approval, choose the best on validation, evaluate on the held-out test and save a separate copy.” Check the client's own billing settings before using a paid model. Use the built-in plan in Studio to stay offline.

The preview shows affected revisions and local files. Approval starts all the listed steps. After a disconnect, check History and the queue first. Request a new plan if the project changed. An external client can see metrics and a short summary. You control keys, file selection, data rights and spending. The lesson can run on CPU.

In a project, open Assistant and start with Advisor. For MCP, use the displayed Codex or Claude Code configuration only in a trusted local client. Back up your configuration first. To disconnect, end the session in Studio and remove the entry. Access is limited to the project and the session. Use a fresh configuration for a new session. Review actions, files and limits before approving a plan. Disconnecting revokes access. To stop a job already in progress, pause it from the window or queue.

Connecting a model in Forge is separate. Use a compatible local server or explicitly enable your own API. A chat subscription does not establish API credit. Check the model, endpoint, tool support, data sent and rates. Leave calls off until you approve the transfer. Interrupting a sent request may still incur a charge. Check any request whose outcome is unknown with the provider before retrying. Keys are protected for the current Windows account.

Agent, teacher and evaluator profiles are independent. Cloud assistant profiles are excluded from training. For a local teacher, verify model terms, allowed use and probability support. Transfer text when vocabularies differ. Review generated responses, edit or remove errors and approve the batch. Fine-tune a copy of the student. Compare the teacher and both students on new tasks. Check format validity and field agreement separately.

### Share the result

After generating a clip in the wizard, choose Continue to export and Output · MP4. A check mark identifies the selected item. Choose Export, then Open folder. To keep a second copy, choose Save another copy. This writes the same clip to a new folder. Select Model · Safetensors separately to transfer the model weights.

The photo app, chat and local API each ship as a folder with an EXE and resources. Keep all files together, including component notices. Check the system libraries on Windows x64. The recipient can run the app without installing Studio. GPU mode uses a compatible OpenCL device for some operations. Choose CPU otherwise. For the API, read the included instructions and client example. Keep the address local and protect the token. The Telegram project includes source and a local test that sends no messages. Live use requires a network connection, a secret supplied through the environment and an allowlist of users.

Check rights to redistribute third-party weights, vocabularies and other materials separately. Where distribution is restricted, choose to omit them. Recipients must legally obtain the exact version and check the hashes using the supplied instructions. This option needs setup before first use.

### Tasks and resources

All tools are available immediately. You can queue multiple training jobs. They run in sequence to avoid competing for memory. Supported context depends on the architecture and engine. The builder calculates shapes for large graphs. Send a compatible decoder to the training wizard or create a smaller copy.
### Appearance and effects

Hover over a home card. The speech recognition waveform moves, denoising smooths the signal and the video frames advance. You can reduce motion in settings.

Open appearance settings to preview 11 themes, create your own palette and adjust the background. New themes include Cosmic Violet, Midnight Blue, Crimson, Emerald and Titanium. Choose one of four effects profiles for maximum quality, balanced performance, economy or minimal effects. Adjust the glow and particle motion separately. Resource saving reduces visual effects during training and generation.

### When a feature is unavailable

- Check Hardware and Storage before training. Make space, stop unneeded jobs, reduce batch size or shorten the context window. To add CUDA later, close Forge and reopen setup for the same version. Select CUDA and choose the existing installation. Use CPU if supported when there is a driver problem.
- The wizard saves intermediate results in the library. In Queue, pause supported runs and resume from a complete checkpoint. Review logs after an interruption. Check diagnostics for personal information before sharing.
- For image generation, open the Horizon example and import its included model. Compare prompts from its vocabulary using a fixed seed. Speech recognition examples cover individual English digits. Russian speech synthesis needs a local copy of `vosk-model-tts-ru-0.7-multi`. Vosk is pretrained. The voice profile adjusts spectrum and timing. Use recordings with the speaker’s permission. The video example predicts brief motion from a first frame and a label.
- Choose a theme in Settings → Interface. You can turn effects off. The UI video memory saving option takes effect at the next launch. Software rendering may increase CPU load. Decorative motion is reduced automatically during computation.

### Library and rollback

Finish jobs and back up the entire folder containing `studio.sqlite3`. In Storage → Import library, choose a source library from 0.2.0, 0.3.0, 0.4.0 or 0.5.0 and a new destination. Review the plan and size before confirming. The operation creates an independent copy. It does not merge libraries. Check models, vocabularies and paused runs after switching. To roll back, return to the previous library from Storage or open the earlier application with its original library. Avoid opening a migrated copy in an old application.

The regular installation defaults to `%LOCALAPPDATA%\ForgeAIStudio\0.6\stable\Data\Experiments\ForgeStudio`. View the current path in Storage. To uninstall, close the application and start `Uninstall.exe` from its directory. Removal targets verified installation files. Projects, settings, modified files and caches stay in place.

### Licences, networking and updates

You can use Studio locally without an account. See `FORGE-LICENSE.txt` and `FORGE-THIRD-PARTY.txt` next to the executable for terms and notices.

The interface connects to a service on this PC. Catalog searches send the query to the selected source. Component and model downloads contact listed suppliers, including GitHub, PyTorch, PyPI and Hugging Face. For offline use, select local files and skip searches and downloads. An optional local model server receives prompts and selected source excerpts when used. Check its own network policy or leave it unused. The camera is used only for requested preview sessions. Setup manifests are in `resources\studio\upstream.json` and `cuda.json`.

Updates require user action. In Updates select a signed `.forge-update` file beside its matching installer. Check the version, size and changes. You can postpone installation. Finish any active jobs, back up your library and choose a separate folder before proceeding. No unattended installation is enabled. Studio verifies the update package. The installer does not carry a Windows publisher signature.
