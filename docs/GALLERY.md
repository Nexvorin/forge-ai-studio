# Галерея · Studio gallery

[English overview](../README.md) · [На русском](../README.ru.md) · [Все руководства / Guides](../GUIDE.md)

Снимки сделаны в изолированных учебных проектах Forge AI Studio 0.3.0. Нажмите на снимок, чтобы рассмотреть детали. В конце страницы есть ссылки на оба языка.

Captured in disposable 0.3.0 demo projects. Open any screenshot for the full view. Both interface languages are linked below.

## Запуск · Startup

![Запуск и переход на главную страницу / Launch and transition to Home](screenshots/v030/startup.gif)

| Тёмная тема / Dark | Светлая тема / Light |
| --- | --- |
| ![Главная](screenshots/v030/home-ru.png) | ![Home](screenshots/v030/light-en.png) |

## Обучение и проверка · Training and evaluation

![Ход обучения классификатора / Live classification run](screenshots/v030/training.gif)

При переносе с ResNet-18 обучалась головка классификации. Использованы 34 фото для обучения, 10 для проверки и 4 для теста. После 20 эпох получено 10/10 на проверке и 4/4 на тесте. По четырём примерам нельзя судить о качестве на всех фотографиях. Веса ResNet-18 в комплект не входят.

The classifier head trained on a frozen ResNet-18. The split was 34 training, 10 validation and 4 test photos. After 20 epochs the run scored 10/10 validation and 4/4 test. Four test photos are too few to establish real-world accuracy. The pretrained weights are separate.

| Кошка / Cat | Собака / Dog |
| --- | --- |
| ![Проверка на кошке](screenshots/v030/test-cat.png) | ![Prediction on a held-out dog](screenshots/v030/test-dog.png) |

## Языковая модель · Language model

| 300 шагов на CPU / CPU training | Ответ на отложенный вопрос / Held-out answer |
| --- | --- |
| ![Parcel routing](screenshots/v030/language-en.png) | ![Observed answer for toys going to Oslo](screenshots/v030/language-chat-en.png) |

## Генерация · Image generation

| Сборка модели / Model design | Результат / Output |
| --- | --- |
| ![Параметры DiT и Flow Matching](screenshots/v030/generator-expert.png) | ![Настоящий результат Forge Pixel на запрос «фиолетовые горы»](screenshots/v030/generation.png) |

Слева открыт конструктор DiT. Справа результат **другой модели, Forge Pixel**, обученной на 54 синтетических пейзажах с подписями. Модель содержит 1 182 720 параметров. После 600 шагов при размере пакета 12 студия увеличила изображение с 48 × 32 до 768 × 512. Использованы DDIM, 36 шагов, seed 42 и сила подсказки 1,15.

The left panel configures DiT. The output on the right came from a separate **Forge Pixel** run with 54 captioned synthetic landscapes, 1,182,720 parameters, 600 steps and batch size 12. Studio enlarged 48 × 32 to 768 × 512. Sampling used DDIM, 36 steps, seed 42 and guidance 1.15.

[Почему результаты зависят от подписей](IMAGING.md) · [How well does text transfer?](IMAGING.en.md) · [Данные эксперимента / Experiment records](screenshots/imaging/report.json)

## Все экраны · Full-size images

| Раздел / Screen | Русский | English |
| --- | --- | --- |
| Заставка / Splash | [Открыть](screenshots/v030/splash-ru.png) | [Open](screenshots/v030/splash-en.png) |
| Главная / Home | [Тёмная](screenshots/v030/home-ru.png) · [Светлая](screenshots/v030/light-ru.png) | [Dark](screenshots/v030/home-en.png) · [Light](screenshots/v030/light-en.png) |
| Создание проекта / New project | [Открыть](screenshots/v030/create-project.png) | [Open](screenshots/v030/create-project-en.png) |
| Уроки / Lessons | [Кошки и собаки](screenshots/v030/lessons.png) | [Cats and dogs](screenshots/v030/lessons-en.png) |
| Язык / Language | [График](screenshots/v030/language.png) · [Чат](screenshots/v030/language-chat.png) | [Curve](screenshots/v030/language-en.png) · [Chat](screenshots/v030/language-chat-en.png) |
| Профи / Pro | [Конструктор](screenshots/v030/professional.png) | [Builder](screenshots/v030/professional-en.png) |
| Датасет / Dataset | [Состав выборок](screenshots/v030/dataset.png) | [Splits](screenshots/v030/dataset-en.png) |
| Классификация / Classification | [Настройки Forge CNN](screenshots/v030/recognition.png) | [Forge CNN settings](screenshots/v030/recognition-en.png) |
| Обучение / Training | [График](screenshots/v030/training.png) | [Metrics, RU](screenshots/v030/metrics.png) |
| Генерация / Generation | [Профи](screenshots/v030/generator-expert.png) | [Data](screenshots/v030/image-dataset-en.png) · [Preset](screenshots/v030/generator-en.png) |
| Энкодер и связь / Text conditioning | [Сборка](screenshots/imaging/bridge.ru.png) | [Components](screenshots/imaging/bridge.en.png) |
| Оборудование / Hardware | [Мониторинг](screenshots/v030/hardware.png) | [Monitoring, RU](screenshots/v030/hardware.png) |

На снимке мониторинга CUDA была отключена для этой тестовой сессии. [Как включить ускорение](GPU.md). Обложки на главной странице описаны в [разделе оформления](ARTWORK.md).

CUDA was disabled for the monitoring capture. See [GPU setup](GPU.en.md) and [Home artwork](ARTWORK.md).
