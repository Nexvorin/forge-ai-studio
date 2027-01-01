# Forge AI Studio 0.6.0 · Windows x64

[Русский](#русский) · [English](#english) · [GitHub Releases](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0) · [SHA256SUMS.txt](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/SHA256SUMS.txt)

## Русский

### Установка

1. Сохраните проекты. Нужны Windows x64 и [Microsoft Visual C++ x64](https://learn.microsoft.com/ru-ru/cpp/windows/latest-supported-vc-redist?view=msvc-170). Для базовой установки оставьте минимум 3 ГиБ. Для CUDA 13.2 понадобится совместимая NVIDIA с подходящим драйвером и ещё 10 ГиБ. Для датасетов, моделей и контрольных точек выделите отдельное место.
2. Скачайте [Forge-AI-Studio-0.6.0-windows-x64.exe](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/Forge-AI-Studio-0.6.0-windows-x64.exe) (97 664 616 байт). В папке загрузки выполните в PowerShell следующую команду. Сравните результат со всей строкой под командой и с [манифестом](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/SHA256SUMS.txt). Если значения различаются, не запускайте файл.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath ".\Forge-AI-Studio-0.6.0-windows-x64.exe"
```

`9c6183be6ff50433e3b288722f6959977befb0d7276dde050b8ddeeacdc5ee8e`

3. Установщик не имеет подписи издателя Windows. Не отключайте защиту системы. Запустите проверенный файл, выберите язык и новую локальную папку с путём до 88 символов. Для CPU хватает стандартной установки. Выберите CUDA при необходимости. Установщик не меняет драйверы.
4. Мастер проверяет десять архивов объёмом около 390 МБ. Для CUDA дополнительно загружается около 2,26 ГБ. Дождитесь окончания распаковки. Запустите `Forge AI Studio.exe` из папки установки или через созданный ярлык.
5. Откройте **Конструктор → Академия** или **Бирки отправлений → Начать на CPU**. Идите по вкладкам слева направо. [Подробный пример](GUIDE.md#первый-запуск).

### Если компьютер без сети

На компьютере с доступом в интернет скачайте файлы [основного списка](docs/v060/upstream.json), при необходимости добавьте [список CUDA](docs/v060/cuda.json). В каждой строке указаны URL, SHA-256 и размер в байтах. Сохраните архивы без распаковки в папку `Forge-Packages` рядом с установщиком. Имена должны совпадать с именами в URL после декодирования, включая знак `+`. Перенесите этот комплект на другой компьютер и запустите `.\Forge-AI-Studio-0.6.0-windows-x64.exe /OFFLINE` из PowerShell. При несовпадении размера или хеша замените повреждённый архив оригиналом.

### Переход с предыдущей версии

Завершите задачи и сохраните всю папку библиотеки с `studio.sqlite3`. Для переноса из версий 0.2.0–0.5.0 выберите **Хранилище → Импорт библиотеки**, укажите исходную библиотеку и новую папку. Проверьте копию до удаления прежней установки. Для возврата откройте исходную библиотеку в прежней версии. Не открывайте новую копию старой программой. Для удаления программы закройте её и запустите `Uninstall.exe` в папке установки.

## English

### Setup

1. Back up your work. Use Windows x64 and the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170). Allow at least 3 GiB for the base install. Optional CUDA 13.2 requires compatible NVIDIA hardware, a suitable driver and another 10 GiB. Keep additional space for datasets, models and checkpoints.
2. Download [Forge-AI-Studio-0.6.0-windows-x64.exe](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/Forge-AI-Studio-0.6.0-windows-x64.exe) (97,664,616 bytes). Run this PowerShell command in the download folder. Compare the entire result with the value below and the [manifest](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/SHA256SUMS.txt). If they differ, do not run the file.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath ".\Forge-AI-Studio-0.6.0-windows-x64.exe"
```

`9c6183be6ff50433e3b288722f6959977befb0d7276dde050b8ddeeacdc5ee8e`

3. Setup has no Windows publisher signature. Keep Windows security enabled. Launch the verified installer, choose your language and select a new local folder with a path of up to 88 characters. The default installation supports CPU. Select CUDA if needed. Setup leaves drivers unchanged.
4. The wizard checks ten archives totalling about 390 MB. CUDA requires roughly 2.26 GB more. Wait for extraction to finish, then launch `Forge AI Studio.exe` from the installation folder or the shortcut.
5. Open **Builder → Academy** or **Parcel labels → Start on CPU** and follow the tabs from left to right. [First project](GUIDE.md#first-launch).

### Offline installation

On a connected PC download the files in the [base list](docs/v060/upstream.json) and optionally the [CUDA list](docs/v060/cuda.json). Each entry contains a URL, SHA-256 and size in bytes. Keep the archives intact in a folder named `Forge-Packages` next to setup. Preserve the decoded filenames, including the `+` sign. Transfer the folder and setup together, then run `.\Forge-AI-Studio-0.6.0-windows-x64.exe /OFFLINE` in PowerShell. Replace any archive whose hash or size differs with the original file.

### Migrating a library

Finish all jobs and back up the whole folder containing `studio.sqlite3`. To migrate from versions 0.2.0 through 0.5.0, use **Storage → Import library**, choose the old library and a fresh destination. Check the copy before removing your old installation. To roll back, open the original library with the previous version. Avoid opening a migrated copy in an old build. To uninstall, close Studio and run `Uninstall.exe` in its installation folder.
