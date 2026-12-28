# Forge AI Studio 0.3.0 Reforge

**Сторонние компоненты и права на материалы · Third-party software and asset notices**

[Русский](#русский) · [English](#english) · [Справочник / Reference](#reference)

## Русский

### Условия для Forge

Copyright © 2026 Forge AI Studio contributors. [Лицензия на приложение](desktop/public/LICENSE.txt) разрешает бесплатную установку и использование, в том числе для коммерческой работы. Можно бесплатно передавать полный неизменённый установщик вместе с условиями и уведомлениями.

Публикация исходного кода правообладателями сама по себе не даёт разрешения распространять код, изменённые сборки или использовать товарные обозначения Forge. Для просмотра и создания форков на GitHub действуют [условия платформы](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users). Условия [версии 0.2.0](https://raw.githubusercontent.com/Nexvorin/forge-ai-studio/v0.2.0/LICENSE.txt) сохраняются для неё.

Для каждого стороннего компонента действует собственная лицензия. Условия Forge не ограничивают права, предоставленные этими лицензиями или обязательными нормами закона. В [справочнике](#reference) собраны ссылки на дистрибутивы, исходники и тексты лицензий.

### Что входит в поставку

- **В установщик** входят интерфейс, учебные материалы, отдельная копия CPython и 55 пакетов Python. Стандартная библиотека Python упакована в ZIP, средства разработки и графический интерфейс Python исключены. Изменения состава пакетов перечислены в [уведомлениях установщика](desktop/public/THIRD-PARTY.txt).
- **При установке** Electron, PyTorch для CPU, NumPy, PyArrow, Pillow и SentencePiece поступают из [указанных источников](desktop/upstream.json) или из локальных оригинальных архивов. Установщик настраивает параметры запуска Electron, исключает ненужные расширения Pillow и сетевые модули PyArrow. Контрольные суммы относятся к исходным архивам. Microsoft Visual C++ Redistributable x64 устанавливается отдельно.
- **По выбору пользователя** подключаются ускорение CUDA, движок и конвертер llama.cpp, Wasmtime и неофициальная сборка CPython для WASI. Для CUDA, cuDNN и cuSPARSELt действуют отдельные условия NVIDIA. [Перечень CUDA](desktop/cuda.json) содержит адреса и контрольные суммы. Библиотеки получают отдельно, для их распространения действуют условия поставщиков.
- **Предобученные веса** в поставку не входят. Для опционального ResNet-18 см. [точную ревизию модели](https://huggingface.co/timm/resnet18.a1_in1k/blob/491b427b45c94c7fb0e78b5474cc919aff584bbf/README.md) с отметкой Apache-2.0. Перед использованием других весов, адаптеров, токенизаторов, текстовых энкодеров, моделей для подписей или внешних датасетов проверяйте условия именно выбранного файла. Поддержка формата не даёт прав на распространение модели, данных или результатов.

### Изменение и замена компонентов

Динамическую библиотеку FFmpeg в составе Electron можно заменить. Её лицензия LGPL 2.1 или более поздняя разрешает изменять библиотеку и проводить обратный анализ для отладки этих изменений. Вместе с установщиком публикуется [архив исходников FFmpeg с девятью патчами Electron](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-0.3.0-FFmpeg-source.zip).

Исходники файлов certifi и tqdm, к которым применяется MPL 2.0, доступны в установленной среде Python. В состав setuptools входит autocommand 2.2.2 под LGPL 3 или более поздней версии. Его исходники находятся в `setuptools/_vendor/autocommand`. Права на изменение этих компонентов и отладку изменений сохраняются. См. [тексты лицензий](desktop/public/NOTICES.txt) и пути в справочнике.

### Интерфейс и учебные материалы

- Golos Text и JetBrains Mono распространяются по SIL OFL 1.1. У кода KaTeX лицензия MIT, у его шрифтов своя лицензия SIL OFL 1.1. В [уведомлении](desktop/public/THIRD-PARTY.txt) перечислены 12 зарезервированных названий. Иконки Lucide распространяются по ISC, для унаследованных иконок Feather сохранены условия MIT.
- Три декоративные [иллюстрации интерфейса](docs/ARTWORK.md) созданы с помощью ImageGen. Фирменный знак и эффекты выполнены программно. Эти элементы оформления отделены от учебных фотографий и примеров вывода моделей. [Условия OpenAI](https://openai.com/policies/terms-of-use/) описывают права на результаты генерации с учётом применимого законодательства.
- [Русские](examples/routes-ru.jsonl) и [английские](examples/routes-en.jsonl) учебные примеры разрешено бесплатно копировать, изменять, распространять и использовать для обучения на условиях лицензии Forge.
- **48 фотографий с Wikimedia Commons** доступны на условиях CC0 1.0, по 24 фотографии кошек и собак. В [списке источников](examples/pets/sources.json) приведены авторы, страницы работ и контрольные суммы. Из 500-пиксельных миниатюр удалены EXIF, XMP, IPTC и JPEG-комментарии. См. [описание набора](examples/pets/LICENSE.md).
- При подготовке черновиков английских сообщений для 0.2 использовалась [Helsinki-NLP OPUS-MT ru-en](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en) под [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Тексты отредактированы для Forge. Веса переводчика исключены из поставки.

## English

### Forge terms

Copyright © 2026 Forge AI Studio contributors. The [binary license](desktop/public/LICENSE.txt) permits free installation and use, including commercial work. You may share the complete, unchanged installer free of charge with its terms and notices.

Publishing source code does not by itself grant permission to redistribute that code or modified builds, or to use Forge trademarks. [GitHub’s terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users) govern viewing and forking on the service. The [0.2.0 terms](https://raw.githubusercontent.com/Nexvorin/forge-ai-studio/v0.2.0/LICENSE.txt) continue to apply to that release.

Each third-party component retains its own license. Forge terms do not restrict rights granted by those licenses or mandatory law. The [reference](#reference) links to the distributions, sources and license texts.

### Distribution and installation

- **The installer includes** the interface, teaching materials, a private CPython runtime and 55 Python packages. The Python standard library is repacked as a ZIP archive. Python developer tools and GUI components are omitted. The [installer notices](desktop/public/THIRD-PARTY.txt) document package changes.
- **During setup**, Electron, PyTorch for CPU, NumPy, PyArrow, Pillow and SentencePiece come from [pinned providers](desktop/upstream.json) or original local archives. Setup configures Electron launch options and omits unused Pillow extensions and PyArrow networking modules. Checksums cover the original archives. The Microsoft Visual C++ x64 Redistributable is a separate prerequisite.
- **Optional components** include CUDA acceleration, the llama.cpp runtime and converter, Wasmtime and an unofficial CPython WASI build. Separate NVIDIA terms apply to CUDA, cuDNN and cuSPARSELt. The [CUDA manifest](desktop/cuda.json) lists URLs and checksums. The libraries are obtained separately and remain subject to their own redistribution terms.
- **Pretrained weights** are excluded. The [pinned ResNet-18 model card](https://huggingface.co/timm/resnet18.a1_in1k/blob/491b427b45c94c7fb0e78b5474cc919aff584bbf/README.md) lists Apache-2.0 for the optional checkpoint. Check the exact terms of other weights, adapters, tokenizers, text encoders, image captioning models and external datasets before use. Format support grants no redistribution rights to models, data or outputs.

### Modification and replacement

You may replace the FFmpeg shared library in Electron. LGPL 2.1 or later allows modification and reverse engineering to debug those changes. The [corresponding FFmpeg source with nine Electron patches](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-0.3.0-FFmpeg-source.zip) accompanies the installer.

The installed Python runtime contains the source of MPL 2.0 files in certifi and tqdm. Setuptools includes autocommand 2.2.2 under LGPL 3 or later, with source under `setuptools/_vendor/autocommand`. Rights to modify these components and debug changes remain intact. See the [license texts](desktop/public/NOTICES.txt) and the paths below.

### Interface and teaching materials

- Golos Text and JetBrains Mono use SIL OFL 1.1. KaTeX code is MIT-licensed. Its fonts use SIL OFL 1.1 with 12 Reserved Font Names listed in the [notices](desktop/public/THIRD-PARTY.txt). Lucide icons use ISC, with MIT terms retained for inherited Feather icons.
- The three decorative [interface illustrations](docs/ARTWORK.md) were generated with ImageGen. The brand mark and visual effects were created in code. These assets are separate from training photos and model outputs. [OpenAI’s terms](https://openai.com/policies/terms-of-use/) address rights in generated output subject to applicable law.
- You may copy, modify, redistribute and train on the [Russian](examples/routes-ru.jsonl) and [English](examples/routes-en.jsonl) examples free of charge under the Forge license.
- **48 Wikimedia Commons photos** use CC0 1.0, with 24 cats and 24 dogs. The [source list](examples/pets/sources.json) credits the authors and links each file page with the image digests. The 500-pixel-wide thumbnails have EXIF, XMP, IPTC and JPEG comment segments removed. See the [dataset notes](examples/pets/LICENSE.md).
- [Helsinki-NLP OPUS-MT ru-en](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), helped draft English service messages for version 0.2. The messages were edited for Forge. Translation weights are excluded.

## Reference

### Реестр и файлы поставки · Inventory and installed files

[358 записей / 358 entries](docs/COMPONENTS-0.3.0.csv) · [Аудит сборки / Build audit](docs/INSTALLER-AUDIT.md) · [Проверка состава / Inventory checks](desktop/components.py)

Реестр учитывает и инструменты сборки, и отдельные загрузки. У вложенных пакетов и нативных библиотек SHA-256 может относиться к содержащему их файлу. Для npm указан `integrity` из lock-файла. Столбец `declared_terms` отражает сведения из пакета. Для отдельных ресурсов, включая шрифты KaTeX, действуют дополнительные условия.

The inventory includes build tools and separate downloads. For vendored packages and native libraries, SHA-256 may identify the containing file. npm records use lockfile `integrity` values. The `declared_terms` column records package declarations. Individual assets, including KaTeX fonts, can have additional terms.

| Группа / Scope | Записей / Entries | Состав / Contents |
| --- | ---: | --- |
| `core`, `native-python`, `vendored-python` | 77 | CPython, 55 wheels, 9 native libraries, 12 vendored packages |
| `upstream`, `native-pillow` | 14 | Electron, Chromium, Node.js, FFmpeg, 5 CPU wheels, 5 Pillow libraries |
| `frontend-dependency` | 129 | [Зависимости интерфейса / UI dependency lock](frontend/package-lock.json) |
| `installer`, `frontend-build`, `desktop-build`, `python-test` | 114 | NSIS, [инструменты сборки / desktop build tools](desktop/package-lock.json), [тесты / tests](desktop/test-requirements.lock) |
| `optional-cuda`, `optional-gguf`, `optional-wasi` | 19 | 15 CUDA, 2 GGUF, 2 WASI |
| `assets`, `artwork`, `asset-credits` | 5 | Набор фотографий, 3 иллюстрации и перевод / Photo set, 3 illustrations and translation credit |

| Материал / Material | Путь от папки приложения / Path relative to the application |
| --- | --- |
| [Условия Forge / Forge terms](desktop/public/LICENSE.txt) | `FORGE-LICENSE.txt` |
| [Компоненты / Component notes](desktop/public/THIRD-PARTY.txt) | `FORGE-THIRD-PARTY.txt` |
| [Дополнительные лицензии / Additional licenses](desktop/public/NOTICES.txt) | `FORGE-NOTICES.txt` |
| [Реестр / Inventory](docs/COMPONENTS-0.3.0.csv) | `FORGE-COMPONENTS.csv` |
| Electron, Chromium, Node.js, NSIS | `LICENSE`, `LICENSES.chromium.html`, `NSIS-COPYING.txt` |
| [Уведомления интерфейса и шрифтов / UI and font notices](frontend/scripts/notices.mjs) | `resources/studio/frontend/dist/THIRD-PARTY.md`, `resources/studio/frontend/dist/en/THIRD-PARTY.md` |
| [Учебный набор / Teaching set](examples/pets/LICENSE.md) | `resources/studio/examples/pets/LICENSE.md`, `resources/studio/examples/pets/sources.json` |
| [Пакеты Python / Python packages](desktop/cpu-requirements.lock) | `resources/runtime/LICENSE.txt`, `resources/runtime/Lib/site-packages/` |

В каталоге `site-packages` исходные уведомления хранятся в папках пакетов и `*.dist-info`. Для nvidia-ml-py см. заголовок `pynvml.py`. Текст Apache 2.0 для kernels, tokenizers и SentencePiece доступен в `accelerate-1.16.0.dist-info/licenses/LICENSE`.

In `site-packages`, original notices are in package and `*.dist-info` directories. The `pynvml.py` header carries the nvidia-ml-py terms. See `accelerate-1.16.0.dist-info/licenses/LICENSE` for the Apache 2.0 text covering kernels, tokenizers and SentencePiece.

### Правообладатели и первоисточники · Credits and upstream terms

| Компонент / Component | Условия и источники / Terms and sources |
| --- | --- |
| React, Markdown, Lucide | [React MIT](https://raw.githubusercontent.com/facebook/react/main/LICENSE) · [remark-math, rehype-katex MIT](frontend/licenses/remark-math-LICENSE.txt) · [Lucide ISC and Feather MIT](https://lucide.dev/license) |
| Golos Text © 2019 The Golos Text Project Authors | [OFL 1.1](https://raw.githubusercontent.com/google/fonts/main/ofl/golostext/OFL.txt) |
| JetBrains Mono © 2020 The JetBrains Mono Project Authors | [OFL 1.1](https://raw.githubusercontent.com/JetBrains/JetBrainsMono/master/OFL.txt) |
| KaTeX © 2013–2020 Khan Academy and other contributors | [MIT](https://raw.githubusercontent.com/KaTeX/KaTeX/main/LICENSE) |
| KaTeX fonts © 2009–2010 Design Science, Inc. © 2014–2018 Khan Academy | [SIL OFL 1.1](https://openfontlicense.org/open-font-license-official-text/) · [Reserved Font Names](desktop/public/THIRD-PARTY.txt) |
| Wikimedia Commons | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en) · [48 карточек / 48 source pages](examples/pets/sources.json) |
| Windows | [NSIS](https://nsis.sourceforge.io/License) · [Microsoft Visual C++](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170) |
| Electron 45.8.2 | [Release](https://github.com/electron/electron/releases/tag/v45.8.2) · [MIT](https://raw.githubusercontent.com/electron/electron/v45.8.2/LICENSE) · [Chromium](https://chromium.googlesource.com/chromium/src/+/main/LICENSE) · [Node.js](https://raw.githubusercontent.com/nodejs/node/v24.24.0/LICENSE) |
| FFmpeg | [LGPL 2.1+](https://ffmpeg.org/legal.html) · [Chromium revision](https://chromium.googlesource.com/chromium/third_party/ffmpeg/+/9db86ce5b5b454dfc96c435f9f0723012980c37f) · [License text](desktop/public/NOTICES.txt) |
| CPython 3.12.16 | [PSF and bundled components](https://docs.python.org/3.12/license.html) · [Astral build](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215) |
| Python libraries | [PyTorch](https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/LICENSE) · [NumPy](https://raw.githubusercontent.com/numpy/numpy/v2.5.5/LICENSE.txt) · [Apache Arrow](https://raw.githubusercontent.com/apache/arrow/apache-arrow-27.0.0/LICENSE.txt) · [Pillow](https://raw.githubusercontent.com/python-pillow/Pillow/13.0.0/LICENSE) · [libjpeg-turbo](https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/main/LICENSE.md) |
| Apache License 2.0 | [Terms](https://www.apache.org/licenses/LICENSE-2.0) · [SentencePiece](https://raw.githubusercontent.com/google/sentencepiece/master/LICENSE) · [Tokenizers](https://raw.githubusercontent.com/huggingface/tokenizers/main/LICENSE) · [Kernels](https://raw.githubusercontent.com/huggingface/kernels/main/LICENSE) |
| MPL 2.0, LGPL 3+ | [MPL 2.0](https://www.mozilla.org/en-US/MPL/2.0/) · [certifi](https://pypi.org/project/certifi/2026.11.20/) · [tqdm](https://pypi.org/project/tqdm/4.70.2/) · [autocommand](https://pypi.org/project/autocommand/2.2.2/) · [LGPL 3](desktop/public/NOTICES.txt) |
| NVIDIA | [CUDA 13.2.2](https://docs.nvidia.com/cuda/archive/13.2.2/eula/index.html) · [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) · [cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/license.html) |
| llama.cpp | [CPU b13743](https://github.com/ggml-org/llama.cpp/releases/tag/b13743) · [MIT](https://raw.githubusercontent.com/ggml-org/llama.cpp/b13743/LICENSE) · [LLVM OpenMP](https://llvm.org/LICENSE.txt) · [Converter MIT](https://raw.githubusercontent.com/ggml-org/llama.cpp/4e7481175cbd4759df8bee2f1c1a0073effbebd7/LICENSE) |
| WASI | [Wasmtime 51.0.0, Apache 2.0 with LLVM exception](https://github.com/bytecodealliance/wasmtime/blob/v51.0.0/LICENSE) · [CPython 3.15.3](https://docs.python.org/3.15/license.html) · [WASI build](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.15.3) |

This software is based in part on the work of the Independent JPEG Group.
