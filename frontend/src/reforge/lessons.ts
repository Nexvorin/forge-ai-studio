import type { PageId, StudioState } from '../studio'

export type LessonStep = {
  instruction: string, marker: string, signal?:string, job?:string, route?:PageId, test?:[string,string,number]
}
export type Lesson = {
  title:string, goal:string, resources:string, expected:string, tip:string,
  page:PageId, target?:string, steps:LessonStep[], prerequisite?:number
}

export function lessons(state: StudioState): Lesson[] {
  const language = state.items.find(i=>i.kind==='model' && !i.meta.draft && !i.meta.inference_only)
  const run = state.jobs.find(j=>['train','vision_train','imaging_train'].includes(j.kind) && j.latest?.step!=null)
  const base = state.items.find(i=>i.kind==='imaging_model' && !i.meta.adapter && i.meta.dataset && i.meta.architecture==='forge-pixel-v1')
  return [
    { title:'Знакомство со студией',page:'home',
      goal:'Найдите данные, управление задачами и результаты.',
      resources:'Достаточно запущенной студии.',expected:'Вы знаете, где начать и как вернуться к работе.',
      tip:'При узком окне разделы доступны через меню в левом верхнем углу.',
      steps:[
        {marker:'mode',instruction:'Выберите простой режим или режим «Профи». Режим определяет, сколько настроек вы видите.'},
        {marker:'nav-datasets',route:'datasets',instruction:'Откройте «Датасеты». Здесь хранятся подготовленные примеры.'},
        {marker:'nav-queue',route:'queue',instruction:'Откройте очередь. Тут можно приостановить запуск и продолжить с контрольной точки.'},
        {marker:'nav-models',route:'models',instruction:'Откройте «Модели». Здесь можно выбрать обученную версию для проверки и экспорта.'},
        {marker:'nav-lessons',route:'lessons',instruction:'Перейдите в «Уроки». Любой из них можно пройти повторно.'},
      ]},
    { title:'Что такое нейросеть',page:'language',target:'demo',
      goal:'Разберитесь, как примеры превращаются в предсказание. Веса сети — числа, которые меняются во время обучения.',
      resources:'Встроенные диалоги о сортировке посылок. Вычисления не требуются.',
      expected:'Вы различаете примеры для обучения и примеры для проверки.',
      tip:'Запомненные ответы не гарантируют успеха на новых вопросах.',
      steps:[
        {marker:'language-diagram',instruction:'Раскройте «Как устроен эксперимент». Город в вопросе помогает модели выбрать цвет ящика.'},
        {marker:'language-diagram',instruction:'На каких примерах лучше измерять качество?',test:['На новых, отложенных заранее','На тех же, что изучала сеть',0]},
      ]},
    { title:'Подготовка первого датасета',page:'prepare',target:'lesson',
      goal:'Проверьте диалоги и отложите часть данных для оценки.',
      resources:'192 пары вопросов и ответов в формате JSONL из комплекта студии.',
      expected:'В библиотеке появится проверенный набор диалогов.',
      tip:'Если видны лишние поля или неверные символы, проверьте кодировку и соответствие столбцов.',
      steps:[
        {marker:'text-demo',signal:'text-added',instruction:'Добавьте учебный пример. Оригинальный файл останется на месте.'},
        {marker:'text-preview',signal:'text-previewed',instruction:'Нажмите «Проверить» и посмотрите, распознаны ли роли вопроса и ответа.'},
        {marker:'text-create',job:'prepare',instruction:'Оставьте ненулевую долю для проверки и подготовьте датасет. Дождитесь записи версии.'},
      ]},
    { title:'Обучение простой языковой модели',page:'language',target:'demo',
      goal:'Обучите маленький Transformer выбирать цвет ящика по адресу.',
      resources:'Встроенный корпус и CPU. Студия сама соберёт словарь и модель.',
      expected:'Появятся контрольные точки и возможность проверить ответ в чате.',
      tip:'Если кнопка запуска недоступна, проверьте свободное место и состояние очереди.',
      steps:[
        {marker:'language-start',job:'train',instruction:'Нажмите «Обучить на CPU». Сначала появятся данные и токенизатор, затем измерения обучения.'},
        {marker:'language-chat',route:'chat',instruction:'Откройте чат по кнопке проверки. В нём уже будет отложенный вопрос.'},
        {marker:'language-send',job:'generate',instruction:'Отправьте вопрос. Дождитесь ответа модели и сравните его с эталоном.'},
      ]},
    { title:'Распознавание кошек и собак',page:'vision',target:'pets',
      goal:'Научите классификатор отличать кошек от собак и оцените его на новых фото.',
      resources:'48 фотографий CC0 из комплекта. Для первого опыта хватит CPU.',
      expected:'Вы увидите долю верных ответов и вероятности классов на выбранном изображении.',
      tip:'На четырёх тестовых фото один промах меняет точность на 25 пунктов. Для надёжной оценки соберите больше независимых фото.',
      steps:[
        {marker:'vision-import',job:'vision_import',instruction:'Добавьте учебные фото. Проверьте два класса и разбиение выборки.'},
        {marker:'step-2',instruction:'Перейдите к настройкам и выберите небольшой эксперимент.'},
        {marker:'vision-start',job:'vision_train',instruction:'Начните обучение. Сравните ошибку и точность на проверке, дождитесь сохранения.'},
        {marker:'vision-test',instruction:'Перейдите к проверке своей модели. Качество на тестовых фото важнее уверенности на одном снимке.'},
      ]},
    { title:'Разметка объектов',page:'vision',target:'annotate',
      goal:'Покажите модели, какой участок кадра относится к объекту.',
      resources:'Учебные изображения или своя папка. Выберите обнаружение объектов.',
      expected:'Редактор сохранит рамки или контуры в версии разметки.',
      tip:'Рамка должна плотно охватывать весь объект. Проверьте, что разметка соответствует классу.',
      steps:[
        {marker:'vision-import',job:'vision_import',instruction:'Импортируйте изображения для разметки и откройте редактор.'},
        {marker:'vision-draw',instruction:'Выберите инструмент разметки. Обведите объект и укажите класс.'},
        {marker:'vision-save',signal:'vision-saved',instruction:'Сохраните разметку и дождитесь подтверждения записи.'},
      ]},
    { title:'Генерация первого изображения',page:'imaging',target:'demo',
      goal:'Обучите небольшую модель убирать шум и создавать учебные пейзажи по подписи.',
      resources:'Встроенный генератор примеров, CPU и свободное место для точек.',
      expected:'Созданная картинка и её параметры появятся в библиотеке.',
      tip:'Учебная модель знает только признаки из своих подписей. Для повторения результата сохраните seed и версию весов.',
      steps:[
        {marker:'imaging-import',job:'imaging_import',instruction:'Создайте учебный набор и посмотрите подписи в галерее.'},
        {marker:'imaging-settings',instruction:'Откройте настройки. Для первого запуска выберите обучение с нуля.'},
        {marker:'imaging-start',job:'imaging_train',instruction:'Начните обучение. Проследите за промежуточными образцами и дождитесь завершения.'},
        {marker:'imaging-test',instruction:'Перейдите в генератор с сохранённой моделью.'},
        {marker:'imaging-generate',job:'imaging_generate',instruction:'Укажите описание из словаря модели, задайте seed и создайте изображение.'},
      ]},
    { title:'Создание собственной LoRA',page:'imaging',target:'lora',prerequisite:base?undefined:6,
      goal:'Обучите небольшой адаптер, сохранив исходные веса генератора.',
      resources:'Модель из урока 6 и изображения с подписями.',
      expected:'В библиотеке появится отдельный адаптер к исходной модели.',
      tip:'Если адаптер не подходит, проверьте версию базовой модели. Сравнивайте результаты с одним seed.',
      steps:[
        {marker:'imaging-lora',instruction:'Выберите режим LoRA и базовую модель. Проверьте датасет и вернитесь к настройкам.'},
        {marker:'imaging-start',job:'imaging_lora',instruction:'Запустите обучение LoRA. Изменения будут сохранены отдельно.'},
        {marker:'imaging-test',instruction:'Откройте генератор и сравните один запрос с разной силой адаптера.'},
        {marker:'imaging-strength',signal:'imaging-strength-changed',instruction:'Измените силу адаптера. При нуле вы увидите действие исходной модели.'},
        {marker:'imaging-generate',job:'imaging_generate',instruction:'Создайте изображение с выбранным адаптером. Сравните его с оригиналом.'},
      ]},
    { title:'Как понять график обучения',page:run?.kind==='vision_train'?'vision':run?.kind==='imaging_train'?'imaging':'train',
      target:run?.id,prerequisite:run?undefined:3,
      goal:'Сопоставьте показание с шагом обучения и поймите направление изменения метрики.',
      resources:'Любой запуск с измерениями.',expected:'Вы умеете читать точные значения на графике.',
      tip:'Смотрите на несколько измерений подряд. Отдельная точка может сильно колебаться.',
      steps:[
        {marker:'chart-value',signal:'chart-read',instruction:'Нажмите на линию графика или выберите точку стрелками. Слева направо идут шаги обучения.'},
        {marker:'chart-value',instruction:'Как обычно меняется ошибка при успешном обучении?',test:['Растёт без ограничений','В среднем снижается',1]},
      ]},
    { title:'Переобучение и как его избежать',page:'create',
      goal:'Научитесь замечать момент, когда модель начинает запоминать примеры.',
      resources:'Конструктор языковой модели. Запускать обучение не потребуется.',
      expected:'Вы сможете задать остановку при отсутствии улучшений на проверке.',
      tip:'Нельзя оценивать качество на копиях обучающих примеров. Отложите независимую выборку заранее.',
      steps:[
        {marker:'stop-options',instruction:'Откройте условия остановки. Задайте число проверок без улучшения больше нуля.',signal:'patience-set'},
        {marker:'stop-options',instruction:'Ошибка на обучении падает, а на проверке растёт. Как поступить?',test:['Сравнить с более ранней точкой','Продолжать до нулевой ошибки',0]},
      ]},
    { title:'Сохранение и использование модели',page:'models',target:language?.id,prerequisite:language?undefined:3,
      goal:'Выгрузите сохранённую версию языковой модели в отдельный каталог.',
      resources:'Обученная языковая модель и место на диске для копии.',
      expected:'Вы получите автономный экспорт и сможете повторно подключить его через импорт.',
      tip:'Храните вместе веса, конфигурацию и токенизатор. Сравните ответы до и после повторного импорта.',
      steps:[
        {marker:'model-export',job:'export_model',instruction:'Выберите контрольную точку и нажмите «Экспорт». Сохраните комплект Forge с весами Safetensors.'},
        {marker:'nav-queue',route:'queue',instruction:'Перейдите в очередь. Здесь сохранена история запусков.'},
        {marker:'completed-export',instruction:'Выберите завершённую задачу экспорта и найдите расположение результата.'},
      ]},
  ]
}
