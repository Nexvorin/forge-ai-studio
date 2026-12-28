# Forge AI Studio 0.3.0 · Reforge

## Русский

### Установка и запуск

1. Используйте Windows x64, системные библиотеки Microsoft Visual C++ x64 и обычную учётную запись. Для CPU требуется 3 ГиБ свободного места, для CUDA дополнительно 10 ГиБ. Данные и модели занимают место сверх этого объёма.
2. Установщик не подписан. Сверьте SHA-256 с доверенным перечнем релиза. Сохраняйте включёнными средства защиты Windows. При необходимости ознакомьтесь с [официальной инструкцией Microsoft](https://learn.microsoft.com/ru-ru/cpp/windows/latest-supported-vc-redist?view=msvc-170). Forge не меняет системные библиотеки.
3. В первом окне мастера выберите русский или английский язык. Укажите новую папку на локальном диске с путём до 88 символов. По умолчанию это `%LOCALAPPDATA%\Programs\Forge AI Studio 0.3.0`. Установка проходит рядом с 0.2.0. Существующая программа, ярлыки и библиотека остаются на месте.
4. Мастер проверяет шесть архивов объёмом 342,2 МБ по SHA-256. Источники перечислены в `resources/studio/upstream.json`. Для установки без сети положите оригинальные файлы в папку `Forge-Packages` рядом с установщиком. Запуск с ключом `/OFFLINE` отключает догрузку. После установки учебные данные и вычисления доступны локально.
5. Откройте `Forge AI Studio.exe` в выбранной папке. Для первого опыта выберите урок «Кошки и собаки». Набор из 48 фотографий CC0 позволяет пройти весь процесс. Для оценки качества на собственных задачах нужны независимые данные.
6. Для ускорения на совместимой NVIDIA можно выбрать CUDA 13.2 в мастере. Это ещё 2,26 ГБ из PyTorch и PyPI. Ознакомьтесь с условиями в `FORGE-THIRD-PARTY.txt`. Список архивов находится в `resources/studio/cuda.json`. Драйверы установка не изменяет. Если проверка CUDA не прошла, остаётся рабочая среда CPU.

Чтобы добавить CUDA позже, закройте студию. Снова откройте тот же установщик 0.3.0, отметьте CUDA, выберите папку установленной версии 0.3.0 и подтвердите добавление. Мастер проверит установленную среду и предоставит отдельную копию для GPU после успешной проверки устройства.

### Перенос, восстановление и удаление

В разделе **Хранилище → Импорт библиотеки** выберите закрытую папку прежней библиотеки с `studio.sqlite3`, затем укажите новую папку. Проверьте план и подтвердите копирование. Оригинал и копия останутся независимыми.

Новая библиотека по умолчанию находится в `%LOCALAPPDATA%\ForgeAIStudio\Data\Experiments\ForgeStudio`. Перед переносом завершите задания и сделайте резервную копию. Сохраняйте оригинал версии 0.2.0 для отката. Не подключайте к нему библиотеку, созданную новой версией. Для возврата завершите задания Reforge и откройте прежнюю программу с её исходной библиотекой.

При ошибке контрольной суммы проверьте источник, размер и имя файла. В имени колеса PyTorch нужен знак `+`. Отменить установку можно в окне прогресса. Папка приложения появляется после проверки. Если среда не проверена, выберите новую локальную папку и убедитесь в наличии свободного места и Visual C++ x64.

Для удаления остановите задания, закройте окно и запустите `Uninstall.exe` из папки установки. Удаляются проверенные файлы текущей версии. Посторонние и изменённые файлы, проекты и кэш остаются. Установка не регистрируется в списке приложений Windows.

## English

### Installation and launch

1. Use Windows x64 with the Microsoft Visual C++ x64 runtime and a standard user account. Allow 3 GiB of free space for CPU installation, plus 10 GiB for optional CUDA. Models and datasets require additional space.
2. This installer is unsigned. Compare its SHA-256 with the trusted release checksum. Keep Windows security protections enabled. Consult the [Microsoft instructions](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170) if needed. Forge does not modify system runtimes.
3. Choose English or Russian in the first setup dialog. Select a new folder on a local disk with a path up to 88 characters. The default is `%LOCALAPPDATA%\Programs\Forge AI Studio 0.3.0`. This is a side-by-side upgrade. Your existing 0.2.0 application, shortcuts and library stay in place.
4. Setup checks the SHA-256 digests of six archives, 342.2 MB in total. See `resources/studio/upstream.json` for their sources. For offline installation, put the original archives in `Forge-Packages` next to the installer and start setup with `/OFFLINE`. The tutorial and computations work locally after setup.
5. Open `Forge AI Studio.exe` in the selected folder and try the Cats and dogs lesson. Its 48 CC0 photos let you explore the workflow. Use independent examples to evaluate real-world quality.
6. For a compatible NVIDIA device, select CUDA 13.2 in setup. This adds 2.26 GB from PyTorch and PyPI. Review `FORGE-THIRD-PARTY.txt` and the manifest in `resources/studio/cuda.json`. Setup does not change drivers. The CPU installation stays available if the GPU check fails.

To add CUDA later, close the studio. Reopen the same 0.3.0 installer, select CUDA, choose your existing 0.3.0 folder and confirm the addition. Setup verifies the installed runtime and enables the separate GPU runtime only after a device test succeeds.

### Migration, recovery and removal

In **Storage → Import library**, choose the closed library folder containing `studio.sqlite3`, then select a new folder. Review the plan and confirm copying. The original and copy remain independent.

The default library is `%LOCALAPPDATA%\ForgeAIStudio\Data\Experiments\ForgeStudio`. Finish running jobs and make a backup before transferring data. Keep the original 0.2.0 library for rollback. To return to 0.2, finish Reforge jobs and open the previous application with its original library. Avoid opening a Reforge library in an older application.

If a checksum fails, check the source, size and filename. The PyTorch wheel name must include a literal `+`. Use the progress window to cancel setup. The application folder appears after verification. If the runtime check fails, choose a fresh local folder and check available space and Visual C++ x64.

To remove Reforge, stop all jobs, close the window and run `Uninstall.exe` from the installation directory. Removal keeps modified and unrelated files, projects and caches. Setup creates no entry in Windows Installed apps.
