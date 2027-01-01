# Forge AI Studio 0.6.0 · Windows x64

[Русский](#русский) · [English](#english) · [GitHub Releases](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0)

`Forge-AI-Studio-0.6.0-windows-x64.exe`

SHA-256 `9c6183be6ff50433e3b288722f6959977befb0d7276dde050b8ddeeacdc5ee8e`

## Русский

| Проверка | Результат |
| --- | --- |
| Установка | В пустую папку на CPU и отдельно с CUDA, оба кода выхода 0. Проверены отмена, отсутствующий архив, повреждённый архив и занятая папка. Тест удаления сохранил пользовательские файлы. |
| Целостность | Установленная программа совпала с манифестом по 11 986 базовым файлам. Проверена подпись файла обновления. Установщик не подписан сертификатом Windows. |
| Загрузка компонентов | Ответили 10 базовых и 15 дополнительных адресов. Длины совпали. Для установки использованы локальные архивы, проверенные по SHA-256. |
| Интерфейс | 30 снимков на каждом языке, включая 2560×1080 и масштабирование. 11 тем и своя палитра, перезапуск, отключение эффектов, пауза фона на время обучения. |
| Обучение | В установленных средах CPU и NVIDIA RTX 5070 Ti с CUDA 13.2 модель из 39 072 параметров прошла по 16 эпох. По 18 из 18 правильных ответов на учебном тесте. Проверены очередь, повторное открытие, прогноз и экспорт. |
| Размер сети | Рассчитана конфигурация из 30 660 137 984 параметров с контекстом 16 384. Выполнена оценка памяти, обучение такой сети не проводилось. |
| Классификация | На синтетических деталях AutoML рассмотрел 3 варианта. F1 на 24 отложенных снимках составила 0,80. Требуется независимая проверка на реальных данных. |
| Экспорт приложений | Для чата и API совпали ответы на 18 запросов. Проверен запуск EXE для фото и совпадение оценки с эталоном. Бот прошёл автономную проверку без отправки сообщений. |
| Мультимедиа | HTTP 200 при экспорте видео и весов. В MP4 декодированы 8 различных кадров. После восстановления модели повторный ролик совпал по SHA-256. Пройдены короткие запуски эффектов, шумоподавления, распознавания речи и генерации изображения. |

Проверки интерфейса выполнялись в изолированном профиле с тем же пакетом интерфейса, что и в выпуске. Проверки вычислений и HTTP выполнены в установленной программе. Результаты учебных наборов не определяют качество других моделей. Работа на других конфигурациях, живое подключение бота и внешние платные API не проверялись.

## English

| Check | Result |
| --- | --- |
| Installation | Clean CPU and CPU plus CUDA installations both exited with code 0. Tested cancellation, missing and corrupt archives and an occupied destination. Test uninstall preserved user files. |
| Integrity | All 11,986 base files matched the build manifest. The update signature verified. The setup executable has no Windows publisher signature. |
| Upstream packages | The ten base and fifteen optional URLs responded with matching sizes. Installations used local archives verified by SHA-256. |
| Interface | 30 captures per language, including 2560×1080 and zoom. Checked 11 themes, a custom palette, restart, effects off and motion suspension during training. |
| Training | Installed CPU and NVIDIA RTX 5070 Ti with CUDA 13.2 each ran 16 epochs on a 39,072-parameter model. Both matched 18 of 18 tutorial answers. Queueing, reopening, prediction and export passed. |
| Model size | Estimated memory for 30,660,137,984 parameters with a 16,384-token context. Training a model of this size was outside the test. |
| Classification | AutoML considered three variants on simulated parts. F1 reached 0.80 on 24 held-out images. Independent real-world validation is essential. |
| App export | Chat and local API matched all 18 reference predictions. The photo EXE ran and matched the reference score within tolerance. The bot ran an offline test without sending messages. |
| Media | Video and model export returned HTTP 200. The MP4 decoded into eight distinct frames. The regenerated video after restoring the model had the same SHA-256. Short effects, denoising, speech recognition and image generation checks passed. |

UI tests used an isolated profile with the same interface bundle as the release. Compute and HTTP checks ran in the installed application. Tutorial results do not predict performance on other datasets. Other hardware configurations, live bot messaging and paid external APIs were not tested.
