# Сборка Forge AI Studio 0.3.0 Reforge для Windows

[English](BUILD.en.md) · [Установка и откат](INSTALL.md) · [Проверка поставки](INSTALLER-AUDIT.md) · [Компоненты](COMPONENTS-0.3.0.csv)

## Подготовка

Выполняйте команды из корня отдельной рабочей копии в новом окне PowerShell с обычными правами. Понадобятся Windows x64, интерактивный рабочий стол, Git, Python 3.12 x64 с venv и Node.js с npm. Для сборки использовались Python 3.12.10 и Node.js 24.24.0. В установленном приложении работает отдельный CPython 3.12.16. Для сборки установщика достаточно CPU.

Нужна новая папка проекта без готовых зависимостей и артефактов. `npm ci` пересоздаёт `node_modules`, Vite заменяет `frontend/dist`. Команды установки тестируют только выделенные подкаталоги `build/reforge/packaging`. Папка `release/reforge` должна отсутствовать или быть пустой. Сохраните прежние версии отдельно. Не запускайте сборку из папки с пользовательскими моделями, проектами или датасетами.

Полный выпуск проверяет состав рабочей копии через Git, включая новые файлы. При работе с распакованным архивом без Git можно собрать приватную копию ключом `--unpacked` или собрать установщик без ключей, минуя этап финального оформления. Проверка повторяемости сравнивает версии, состав и хеши входных файлов. Гарантии побайтового совпадения EXE на разных компьютерах нет.

```powershell
$pack = Join-Path (Get-Location).Path 'build\reforge\packaging'
$pool = Join-Path $pack 'pool'
$dev = Join-Path $pack 'dev-venv'
$python = Join-Path $dev 'Scripts\python.exe'
New-Item -ItemType Directory -Force -Path "$pool\wheels", "$pool\Forge-Packages", "$pool\test", "$pack\temp" | Out-Null
if (Test-Path -LiteralPath $dev) { throw 'Use a fresh build directory.' }
$env:TEMP = "$pack\temp"
$env:TMP = "$pack\temp"
$env:FORGE_AI_ROOT = "$pack\qa-root"
$env:FORGE_HOME = "$pack\qa-root\library"
$env:FORGE_CACHE = "$pack\qa-root\cache"
$env:HF_HOME = "$pack\qa-root\hf"
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
py -3.12 -I -m venv $dev
if ($LASTEXITCODE) { throw 'venv' }
```

## Закреплённые материалы

Сохраните файлы в исходном виде. Конкретные версии и SHA-256 для NSIS, CPython и исходников FFmpeg указаны в [таблице входных файлов](INSTALLER-AUDIT.md#повторяемая-сборка--repeatable-build). Переносите архивы с учётом условий правообладателей.

| Место | Что подготовить |
| --- | --- |
| `$pack\nsis-3.13.zip` | Официальный [NSIS 3.13](https://sourceforge.net/projects/nsis/files/NSIS%203/3.13/) в переносимом архиве |
| `$pool\python.tar.gz` | [CPython от Astral](https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz), версия Windows x64 |
| `$pool\Forge-0.3.0-FFmpeg-source.zip` | Исходники и изменения соответствующей библиотеки из комплекта Reforge |
| `$pool\Forge-Packages` | Шесть оригинальных файлов из [upstream.json](../desktop/upstream.json). Три поля каждой записи задают адрес, SHA-256 и размер. В именах замените `%2B` на `+`. |
| `$pool\wheels` | [55 колёс основной установки](../desktop/core-requirements.lock) |
| `$pool\test` | [Три колеса для тестов](../desktop/test-requirements.lock), [pytest](https://pypi.org/project/pytest/9.2.0/), [pluggy](https://pypi.org/project/pluggy/1.7.0/), [iniconfig](https://pypi.org/project/iniconfig/2.3.1/) |

Если кэш колёс уже подготовлен, пропустите следующие две загрузки. Эти команды обращаются к PyPI, запрещают сборку из исходников и проверяют SHA-256.

```powershell
& $python -m pip --isolated --disable-pip-version-check download --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r desktop/core-requirements.lock --dest "$pool\wheels"
if ($LASTEXITCODE) { throw 'core wheels' }
& $python -m pip --isolated --disable-pip-version-check download --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r desktop/test-requirements.lock --dest "$pool\test"
if ($LASTEXITCODE) { throw 'test wheels' }
```

## Сборка интерфейса и окружения для тестов

Проверьте происхождение зависимостей и условия лицензий. [CPU-список](../desktop/cpu-requirements.lock) охватывает все 60 колёс CPU, включая пять из `Forge-Packages`. Установка тестовой среды выполняется строго локально. Файл `requirements.lock` в корне описывает отдельное окружение разработки с CUDA.

`npm ci` обращается к реестру npm, если в выделенном кэше нет требуемых файлов. Для автономной сборки подготовьте кэш `$pack\npm` и добавьте `--offline` к обеим командам `ci`. Установочные сценарии сторонних пакетов отключены. Сценарий проекта `build` компилирует интерфейс на двух языках и формирует тексты лицензий.

```powershell
& $python -B desktop/components.py $pool --check
if ($LASTEXITCODE) { throw 'component inventory' }
& $python -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-index --no-deps --only-binary=:all: --require-hashes --find-links "$pool\wheels" --find-links "$pool\Forge-Packages" --find-links "$pool\test" -r desktop/cpu-requirements.lock -r desktop/test-requirements.lock
if ($LASTEXITCODE) { throw 'CPU test environment' }
npm.cmd --prefix frontend --cache "$pack\npm" --ignore-scripts --no-audit --fund=false ci
if ($LASTEXITCODE) { throw 'frontend npm ci' }
npm.cmd --prefix desktop --cache "$pack\npm" --ignore-scripts --no-audit --fund=false ci
if ($LASTEXITCODE) { throw 'desktop npm ci' }
node .\frontend\scripts\check-i18n.mjs
if ($LASTEXITCODE) { throw 'translations' }
npm.cmd --prefix frontend --cache "$pack\npm" --ignore-scripts run build
if ($LASTEXITCODE) { throw 'frontend build' }
```

## Проверки перед упаковкой

Для повторения проверки зависимостей сохраните открытые выгрузки [npm](https://storage.googleapis.com/osv-vulnerabilities/npm/all.zip) и [PyPI](https://storage.googleapis.com/osv-vulnerabilities/PyPI/all.zip) под именами `npm.zip` и `PyPI.zip` в `$pack`. Проверка локальная. Код выхода 1 требует разбора результатов. В использованном срезе найдено одно совпадение Pillow. Новые совпадения и нативные библиотеки проверяются отдельно. Подробности и остаточные риски приведены в [отчёте](INSTALLER-AUDIT.md).

```powershell
& $python -B desktop/audit.py $pack
```

Запускайте проверки после разбора результатов. Выборка исключает фактический запуск дополнительного движка Wasmtime. Сканер секретов выводит категории и относительные пути. Он проверяет содержимое `docs/screenshots`, учебные фотографии, правила `.gitignore` и наличие рабочих процессов GitHub Actions.

```powershell
& $python -B -m pytest -p no:cacheprovider -q tests/test_public_beta.py tests/test_installer_reforge.py tests/test_installer_review.py tests/test_installer_runners.py tests/test_installer_runtime.py tests/test_installer_wasi.py tests/test_data_sandbox.py tests/test_ml_beta.py::test_gguf_uses_pinned_module_for_embedded_python -k 'not real_wasi'
if ($LASTEXITCODE) { throw 'tests' }
& $python -B desktop/review_sources.py --write-list
if ($LASTEXITCODE) { throw 'source review' }
```

## Установщик и контрольная копия

Закончите изменения приложения, интерфейса и зависимостей. После последней правки интерфейса повторите `npm run build` в `frontend`. Вариант `--qa` предназначен только для локальной диагностики Playwright. В нём открыт инспектор основного процесса. Вариант `--release` закрывает инспектор и создаёт **неподписанный** EXE. Подпись сертификатом не выполняется.

Сборщик проверяет отмену, отсутствие и повреждение архива, автономную установку, совпадение файлов, отказ при занятой папке и сохранность тестовых данных при удалении. Для пользователя не нужны запись в реестр, автозапуск, создание ярлыка или административные права. После строки `Building in` укажите созданный каталог `build-…`, когда команда запросит путь.

```powershell
& $python -B -u desktop/stage.py $pool --release
if ($LASTEXITCODE) { throw 'packaging' }
$work = Read-Host 'Path to the new build-* directory'
& $python -B -u desktop/verify_setup.py $work $pool --keep
if ($LASTEXITCODE) { throw 'offline installation' }
& $python -B -u desktop/runtime_probe.py $work --installed
if ($LASTEXITCODE) { throw 'CPU runtime' }
& $python -B -u desktop/window_probe.py $work --installed --languages --early
if ($LASTEXITCODE) { throw 'window check' }
```

Готовая локальная копия находится в `build/reforge/packaging/local/Forge AI Studio.exe`. Ключ `--keep` требует, чтобы рядом ещё не было `local`, `Forge-Packages` и копии установщика. Сначала завершается проверка CPU, затем проверка окна. Она запускает программу с временными профилями на русском и английском языках, проверяет ранний выход и повторный запуск. Просмотрите снимки собственного окна в каталоге `window-…`. При необходимости добавьте в `docs/screenshots` только проверенные примеры без личных данных.

## Исходники и SHA-256

После подготовки отчётов выполните команды ниже. `delivery.json` в приватной папке сборки связывает проверенные файлы выпуска с хешами исходников программы. Изменения `desktop`, `forge`, `frontend`, `examples`, `requirements.lock` и перечня компонентов требуют новой сборки. Отчёты и снимки можно дополнить до создания ZIP.

```powershell
& $python -B -u desktop/review_sources.py --assemble $work --write-list
if ($LASTEXITCODE) { throw 'source archive and checksums' }
& $python -B -u desktop/review_sources.py --release
if ($LASTEXITCODE) { throw 'release review' }
Get-ChildItem -LiteralPath '.\release\reforge' -File | Get-FileHash -Algorithm SHA256
```

Команда `--assemble` принимает четыре подготовленных файла, добавляет проверенный ZIP исходников, INSTALL.md и SHA256SUMS. Команда `--release` сверяет шесть сумм и каждый файл в ZIP. См. [состав комплекта](INSTALL.md). В него не входят служебные папки, модели и архивы пакетов. Сценарий работает локально без отправки файлов.
