import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { session } from './session.mjs'
import { setTimeout as wait } from 'node:timers/promises'

const questions = [
  ['Что такое токен?', 'Токен — единица текста, для которой в словаре хранится идентификатор.'],
  ['Зачем нужен словарь?', 'Словарь связывает фрагменты текста с числами.'],
  ['Что такое эмбеддинг?', 'Это набор чисел, который представляет слово или другой объект.'],
  ['Как считается длина текста?', 'Длину можно измерить в символах, словах или токенах.'],
  ['Почему идёт дождь?', 'Капли воды в облаке становятся достаточно тяжёлыми и падают на землю.'],
  ['Что такое снег?', 'Снег состоит из кристаллов льда.'],
  ['Где находится Томск?', 'Томск расположен в Западной Сибири, на реке Томь.'],
  ['Где живут пингвины?', 'Многие виды пингвинов обитают в Южном полушарии.'],
  ['Почему тень меняет длину?', 'Меняется положение источника света относительно предмета.'],
  ['Что измеряют часами?', 'Часами измеряют время.'],
  ['Почему металл проводит ток?', 'В металле есть подвижные электроны.'],
  ['Как находят среднее?', 'Сумму чисел делят на их количество.'],
]

await session('workflow', async ({page,button,heading,input,open,shot,output,stamp,app,marker,api}) => {
  const corpus = resolve(output, 'Примеры для проверки ' + stamp + '.jsonl')
  await writeFile(corpus, questions.map(([question, answer]) => JSON.stringify({ question, answer })).join('\n'), 'utf-8')
  await marker('topic-language').click()
  await marker('tool-prepare').click()
  await heading('Обработка данных').waitFor()
  await input('Пути к файлам').fill(corpus)
  await input('Название датасета').fill('Диалоги ' + stamp)
  await button('Проверить').click()
  await page.locator('.sample-columns').waitFor()
  await shot('prepare')
  await button('Подготовить датасет').click()
  await button('Создать токенизатор').click()
  await heading('Токенизаторы').waitFor()
  await input('Название токенизатора').fill('Словарь ' + stamp)
  await input('Целевой размер словаря').fill('640')
  await button('Обучить токенизатор').click()
  await page.locator('.job-progress button').filter({ hasText: 'Создать модель' }).waitFor()
  await page.locator('.tokens span').first().waitFor()
  await shot('tokenizers')
  await page.locator('.job-progress button').filter({ hasText: 'Создать модель' }).click()
  await heading('Создание модели').waitFor()
  await page.locator('.parameter-count').waitFor()
  await input('Название модели').fill('Декодер ' + stamp)
  await button('Эксперт').click()
  await input('Размер модели').selectOption('tiny')
  await input('Блоки').fill('3')
  await input('Контекст').fill('64')
  await page.getByRole('combobox',{name:/^Оптимизатор/}).selectOption('adamw')
  await input('Расписание темпа').selectOption('linear')
  await input('Потоки CPU').fill('1')
  await input('Разогрев, шагов').fill('2')
  await input('Размер батча').fill('2')
  await input('Накопление градиента').fill('2')
  await button('Простой').click()
  await page.getByRole('combobox',{name:/^Оптимизатор/}).waitFor({state:'hidden'})
  await button('Эксперт').click()
  assert.equal(await input('Блоки').inputValue(),'3')
  assert.equal(await input('Расписание темпа').inputValue(),'linear')
  assert.equal(await input('Накопление градиента').inputValue(),'2')
  assert.equal(await input('Устройство').inputValue(), 'cpu')
  await input('Число шагов').fill('12')
  await page.getByText('Проверка и контрольные точки', { exact: true }).click()
  await input('Проверка, каждые N шагов').fill('6')
  await input('Сохранять каждые N шагов').fill('6')
  await page.getByText('Контрольные запросы для эволюции', { exact: true }).click()
  await input('По одному запросу на строку').fill(questions[0][0])
  await input('Генерация каждые N шагов').fill('6')
  await input('Токенов на ответ').fill('10')
  await page.locator('main').evaluate(el => { el.scrollTop = 0 })
  await page.locator('.parameter-count').waitFor()
  await shot('create')
  await button('Быстрый тест производительности').click()
  await page.locator('.bench-result').waitFor({ timeout: 45000 })
  await shot('benchmark')
  await button('Начать обучение').click()
  await heading('Обучение').waitFor()
  await page.locator('main .status-completed').first().waitFor({ timeout: 45000 })
  await button('Открыть в чате').first().waitFor()
  assert.ok(await button('Открыть в чате').count() >= 2)
  await shot('train')
  const file=resolve(output,'measurements.csv')
  await app.evaluate(({dialog},file)=>{
    const original=dialog.showSaveDialog
    dialog.showSaveDialog=async(_owner,options)=>{
      dialog.showSaveDialog=original
      if(options.defaultPath!=='forge-step-series.csv')throw Error('Incorrect export filename')
      return {canceled:false,filePath:file}
    }
  },file)
  await button('Видимый участок в CSV').click()
  let csv=''
  for(let i=0;i<60&&!csv;i++){
    csv=await readFile(file,'utf-8').catch(()=>'')
    if(!csv)await wait(100)
  }
  assert.match(csv,/Шаг;.*Обучение.*Проверка/)
  assert.match(csv,/\n12;/)
  const train=(await api('state')).jobs.find(j=>j.kind==='train')
  assert.equal(train.params.config.layers,3)
  assert.equal(train.params.train.accumulation,2)
  assert.equal(train.params.train.threads,1)
  assert.equal(train.params.train.schedule,'linear')
  assert.equal(train.result.step,12)
  console.log('Transformer',train.params.config.layers,train.params.config.width,train.params.config.context,train.result.tokens)
  await button('Открыть в чате').first().click()
  await heading('Чат').waitFor()
  await button('Настройки диалога').click()
  await input('Новых токенов').fill('16')
  await button('Применить').click()
  await input('Сообщение').fill(questions[0][0] + '\n\n$x^2$\n\n```python\nprint(1)\n```\n\n![alt](https://example.invalid/missing.png)\n\n<img src="https://example.invalid/manual.png" />')
  await button('Отправить').click()
  await button('Повторить').waitFor({ timeout: 45000 })
  await page.locator('.message .katex').first().waitFor()
  await page.locator('.message .code-example .hljs-built_in').first().waitFor()
  assert.equal(await page.locator('.message img').count(),0)
  const user = page.locator('.message.question').first()
  await button('Исходный текст',user).click()
  assert.match(await user.innerText(),/manual\.png/)
  await button('Показать форматирование',user).click()
  await button('Оценить на 4 из 5').click()
  await page.locator('.rating button[aria-pressed="true"]').waitFor()
  await shot('chat')
  await button('Повторить').click()
  await page.locator('.previous').waitFor({ timeout: 45000 })
  await button('Изменить в новой ветке').click()
  const modal = page.locator('dialog[open]')
  await modal.locator('textarea').fill(questions[1][0])
  await button('Создать ветку',modal).click()
  await button('Получить ответ').click()
  await button('Повторить').waitFor({ timeout: 45000 })
  await button('Экспорт',page.locator('main')).click()
  await button('Markdown',modal).click()
  await modal.getByText(/chat\.md$/).waitFor()
  await page.keyboard.press('Escape')
  await open('Мои модели')
  await page.locator('.record-entry[aria-pressed="true"]').getByText('Декодер ' + stamp).waitFor()
  await shot('models')
  await button('Экспорт',page.locator('main')).click()
  await button('Экспортировать',modal).click()
  await page.getByText(/Загрузка проверена/).waitFor({ timeout: 45000 })
  await shot('export')
})
