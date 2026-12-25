# Forge AI Studio 0.2.0 Public Beta

## Русский

### Установка
Для установки нужен интернет. Программа скачает 335 МБ с GitHub, PyTorch и PyPI. Можно заранее поместить проверенные архивы из upstream.json рядом с установщиком в каталог Forge-Packages. После установки учебный пример работает без сети.

Windows 10/11 x64. Для учебного запуска рекомендуем 8 ГБ RAM, 4 ГБ свободного места и современный процессор x64. Для крупных моделей нужна дополнительная память. Если проверка библиотек завершается ошибкой, примите предложение установщика или установите Microsoft Visual C++ Redistributable x64 с https://aka.ms/vc14/vc_redist.x64.exe и повторите установку. Установщик не подписан. Сверьте SHA-256 с файлом релиза и проверьте источник. Не отключайте системную защиту.

Установите в короткий путь в пустой локальной папке своего профиля. Выберите ярлык. Python входит в установщик. PyTorch CPU скачивается при установке. Для CUDA 13.2 нужен совместимый драйвер NVIDIA, 10 ГиБ свободного места и интернет. Сначала ознакомьтесь с условиями NVIDIA в FORGE-THIRD-PARTY.txt. Этот дополнительный режим экспериментальный. При сбое продолжайте на CPU.

### Первый запуск
1. Выберите RU в верхней панели, если открылся английский интерфейс. Смена языка сбрасывает несохранённые поля.
2. Откройте «Главная» → «Первое обучение». Пример «Сортировка посылок» включает 192 вымышленных диалога. Нажмите «Обучить на CPU». Загрузка моделей не нужна.
3. Дождитесь подготовки, создания словаря и обучения до 300 шагов. Лимит обучения 45 секунд. Подготовка занимает дополнительное время. Студия создаст отдельные данные и модель. В разделе «Обучение» сравните ошибку на тренировочных и отложенных примерах.
4. Выберите «Проверить в чате», отправьте предложенный вопрос и раскройте эталон. Ответ может ошибаться. Модель предназначена для одной учебной задачи.
5. Для своих данных откройте «Обработка данных», проверьте образцы и разбиение, создайте словарь и модель. В конструкторе задайте ограничения и проверьте оценку RAM, VRAM и диска. Начните с замера. В разделе обучения поставьте задачу на паузу, дождитесь контрольной точки и только потом продолжайте или закрывайте систему. Закрытие окна не прерывает активную задачу.
6. В «Мои модели» выберите контрольную точку и экспорт Forge. Для дообучения создаётся копия. Для пробной дистилляции подключите своего учителя, выберите ученика с весами и 50 заданий. Проверьте право обучения и отметьте подтверждение в «Обзоре». Сохраните программу, получите пробную партию, проверьте ответы, одобрите примеры и соберите набор с копией ученика. Количество принятых ответов может быть меньше 50. Оригинал не редактируется.

### Данные и ограничения
Библиотека находится в %LOCALAPPDATA%\ForgeAIStudioBeta\Data\Experiments\ForgeStudio. Для больших проектов перенесите её через «Хранилище» на диск с достаточным местом. Приложение не подключает библиотеку 0.1 автоматически. Работайте с копиями. Поиск, загрузка ресурсов и выбранные локальные серверы используют сеть. Проверяйте источники, условия и настройки пересылки локального сервера. Помощь по разделу открывается клавишей F1, команды — Ctrl+K, очередь — Ctrl+J.

Для GGUF в чате нужен отдельно установленный llama-server в PATH. Экспорт GGUF требует дополнительного конвертера. Изолированная проверка кода требует отдельной среды WASI. Эти дополнения, учителя и сторонние модели не входят в комплект. Для удаления остановите задачи, закройте студию и выберите Forge AI Studio Beta в установленных приложениях Windows. Личные данные, эксперименты и кэш сохраняются. Перед их ручным удалением сделайте резервную копию.

## English

Setup downloads 335 MB from GitHub, PyTorch and PyPI. Alternatively, place the pinned archives from upstream.json in Forge-Packages next to the installer. After setup, the demo runs offline.

### Installation
Windows 10/11 x64. For the tutorial we recommend a modern x64 CPU, 8 GB RAM and 4 GB of free space. Larger models require more. If the library check fails, accept the installer’s offer or install Microsoft Visual C++ Redistributable x64 from https://aka.ms/vc14/vc_redist.x64.exe and retry. The installer is unsigned. Check the release SHA-256 and its origin. Keep system protection enabled.

Choose a short, empty local folder in your profile and select the shortcut. Python is bundled. CPU PyTorch is downloaded during setup. Experimental CUDA 13.2 requires a compatible NVIDIA driver, 10 GiB of free space and internet access. Review NVIDIA terms in FORGE-THIRD-PARTY.txt before choosing this option. If setup fails, continue on CPU.

### First run
1. Select EN on the top bar if necessary. Switching languages resets unsaved fields.
2. Go to Home → First run. Parcel routing has 192 fictional conversations. Select Train on CPU. No model downloads are needed.
3. Wait for preparation, vocabulary building and up to 300 steps of training. The training limit is 45 seconds plus preparation time. The studio creates a dataset and model. Compare training and validation loss in Training.
4. Select Test in chat. Send the suggested question and expand the reference answer. This tiny model learns one narrow task and can make mistakes.
5. For your own data, use Prepare data, check samples and splits, then create a tokenizer and model. Review memory and disk estimates. Benchmark before training. Pause a job and wait for its checkpoint before resuming or shutting down. Closing the window leaves active jobs running.
6. Select a checkpoint in My models to export a Forge bundle. Fine-tuning makes a copy. For a pilot distillation, connect your teacher, select a student with weights and request 50 tasks. Review usage rights and tick the confirmation in Overview. Save the program, generate a pilot batch, review responses, approve examples and build the dataset with a student copy. Fewer than 50 answers may pass review.

### Data and limits
The library lives under %LOCALAPPDATA%\ForgeAIStudioBeta\Data\Experiments\ForgeStudio. Use Storage to move large projects to another drive. Your 0.1 library stays separate by default. Keep backups. Catalog searches, downloads and selected local servers use network connections. Check source rights and local server forwarding. Press F1 for section help, Ctrl+K for commands and Ctrl+J for jobs.

GGUF chat requires llama-server on PATH. GGUF export requires an additional converter. Isolated code evaluation requires a separate WASI runtime. These extras, teacher weights and third-party models are excluded. To uninstall, finish or stop jobs, close the studio and remove Forge AI Studio Beta in Windows Installed apps. Personal files, experiments and caches remain. Back them up before manual removal.
