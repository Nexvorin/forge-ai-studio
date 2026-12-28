# Forge AI Studio 0.3.0 · Reforge · Windows x64

[English](#english) · [Русский](#русский) · [v0.3.0](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.3.0) · [SHA256SUMS](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/SHA256SUMS)

**Forge-AI-Studio-0.3.0-windows-x64.exe** · 71 480 955 bytes

SHA-256

```text
cbce8db975df86ca0db09da5faff1ceb32e60a77eec5d1f4c229b85f8fe99ae2
```

PowerShell

```powershell
Get-FileHash -LiteralPath '.\Forge-AI-Studio-0.3.0-windows-x64.exe' -Algorithm SHA256
```

## English

1. Download the [installer](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-AI-Studio-0.3.0-windows-x64.exe) from the [official release](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.3.0). It is **unsigned**. Confirm the source and verify the full digest with the command above before running it. Stop if the digest differs. Keep Windows security protections enabled.
2. Use a standard Windows x64 account with the Microsoft Visual C++ x64 runtime. Choose a language and a **new local folder**. CPU setup requires 3 GiB free and downloads six verified archives, about 342 MB. No system Python is needed.
3. At the end of setup, launch Studio. For subsequent launches open **Forge AI Studio.exe** in the installation folder. Press **Start lesson** on Home. Setup creates no shortcuts.
4. To add NVIDIA CUDA 13.2, finish all jobs, close Studio, reopen this same installer, select CUDA and point it at this installation. Allow 2.26 GB of downloads and another 10 GiB of free space. Check **Hardware → Test GPU**, then select the GPU under **Device**. Select CPU again to switch back.
5. For 0.2.0, back up your library, install in a separate folder and use **Settings → Storage → Import library**. For removal, close Studio and run **Uninstall.exe** from its folder. Keep your backups.

[Offline installation and troubleshooting](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/docs/INSTALL.en.md) · [GPU](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/docs/GPU.en.md) · [Terms](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/LICENSE.txt)

## Русский

1. Скачайте [установщик](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-AI-Studio-0.3.0-windows-x64.exe) со [страницы выпуска](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.3.0). Файл **без цифровой подписи**. Проверьте источник и сравните все 64 символа SHA-256 с помощью команды выше. При несовпадении остановитесь. Оставьте защиту Windows включённой.
2. Используйте обычную учётную запись Windows x64 со средой Microsoft Visual C++ x64. Выберите язык и **новую локальную папку**. Для установки CPU нужны 3 ГиБ и загрузка шести проверяемых архивов общим объёмом около 342 МБ. Устанавливать системный Python не нужно.
3. Запустите студию на последней странице мастера. Для следующих запусков открывайте **Forge AI Studio.exe** в папке установки. На главной нажмите **Начать урок**. Мастер не создаёт ярлыки.
4. Чтобы добавить NVIDIA CUDA 13.2, завершите задания, закройте студию, снова запустите тот же установщик, отметьте CUDA и выберите папку готовой установки. Потребуется загрузить 2,26 ГБ и выделить ещё 10 ГиБ. Нажмите **Оборудование → Проверить GPU**, затем укажите видеокарту в поле **Устройство**. Для возврата выберите CPU.
5. При переходе с 0.2.0 создайте резервную копию, установите новую версию в другую папку и откройте **Настройки → Хранилище → Импорт библиотеки**. Для удаления закройте программу и запустите **Uninstall.exe** из её папки. Сохраните резервные копии.

[Офлайн-установка и помощь](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/docs/INSTALL.md) · [GPU](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/docs/GPU.md) · [Условия](https://github.com/Nexvorin/forge-ai-studio/blob/v0.3.0/LICENSE.txt)

Electron uses FFmpeg under LGPL 2.1 or later. [Source and patches / Исходники и патчи](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-0.3.0-FFmpeg-source.zip).
