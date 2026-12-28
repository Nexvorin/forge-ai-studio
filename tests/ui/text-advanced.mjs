// Real renderer and queue, CPU only. The only input is the shipped synthetic parcel-routing example.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { cp, readFile, realpath, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { build, fresh, root, studio } from './desktop-harness.mjs'

const source = process.argv.slice(2).find(a => !a.startsWith('--'))
const focus = process.argv.includes('--distill') ? 'distill' : process.argv.includes('--retrieval') ? 'retrieval' : ''
assert.ok(!source || /^build-[a-f0-9]{32}$/.test(source))
const base = await fresh('text-advanced-')
const fixture = path.join(base, 'dist')
const dist = path.join(source ? path.join(build, 'vision-test', source) : path.join(root, 'frontend'), 'dist')
assert.equal(await realpath(dist), dist)
await cp(dist, fixture, { recursive:true, force:false, errorOnExist:true })
const examples = (await readFile(path.join(root, 'examples', 'routes-ru.jsonl'), 'utf8'))
  .trim().split(/\r?\n/).map(line => JSON.parse(line))
assert.ok(examples.length >= 188)
console.log('Text advanced', path.basename(base))
const ui = await studio(base, { fixture })
const { page, marker, api, size, shot, settle, errors, close } = ui
const main = page.locator('main')
const dialog = page.locator('dialog[open]')
const field = (name, scope=main) => scope.getByLabel(name).first()
const button = (name, scope=main) => scope.getByRole('button', { name, exact:true }).first()
const click = name => button(name).click()
const text = (value, scope=main) => scope.getByText(value, { exact:true }).first()
const state = () => api('state')
const seen = new Set()
const measured = {}
let stage = ''
function section(name) {
  stage = name
  console.log('text | ' + name)
}
async function capture(name) {
  await main.evaluate(el => el.scrollTo({ top:0, behavior:'instant' }))
  await shot(name)
}
async function checkChatLayout(narrow=false) {
  await settle()
  const bounds = await main.evaluate(el => {
    const form = el.querySelector('.composer').getBoundingClientRect()
    const thread = el.querySelector('.conversation').getBoundingClientRect()
    const nav = el.querySelector('.text-tools').getBoundingClientRect()
    return {extra:el.scrollHeight-el.clientHeight, width:el.scrollWidth-el.clientWidth,
      bottom:form.bottom-innerHeight, height:thread.height, gap:thread.top-nav.bottom}
  })
  assert.ok(bounds.width <= 1 && bounds.height >= 145 && bounds.gap >= 0, JSON.stringify(bounds))
  if (!narrow) assert.ok(bounds.extra <= 1 && bounds.bottom <= 1, JSON.stringify(bounds))
}
async function checkChatNavigation() {
  section('chat navigation and layout')
  await page.keyboard.press('Control+b')
  await page.locator('.shell.compact-nav').waitFor()
  await checkChatLayout()
  await page.locator('button.locale:visible').click()
  await main.getByText(/^Reply limit within this context/).waitFor()
  await main.getByText(/^This small context limits quotes/).waitFor()
  await main.locator('.sources').getByText(/Рязань/).first().waitFor()
  await shot('retrieval-chat-en')
  await page.locator('button.locale:visible').click()
  await page.keyboard.press('Control+n')
  await page.waitForFunction(() => history.state?.target === 'new' && history.state?.page === 'chat')
  await main.locator('.conversation-empty').waitFor()
  assert.equal(await field('Сообщение').inputValue(), '')
  await marker('mode').locator('button').first().click()
  await main.locator('.text-more[aria-expanded=false]').waitFor()
  await size(1280,720)
  await checkChatLayout()
  await main.locator('.text-more').click()
  await main.locator('.text-more[aria-expanded=true]').waitFor()
  await checkChatLayout()
  await main.locator('.text-more').click()
  await size(1280,800,1.5)
  await checkChatLayout(true)
  await field('Сообщение').scrollIntoViewIfNeeded()
  await shot('chat-narrow')
  await size(1672,941)
  await page.keyboard.press('Control+b')
  await page.locator('.shell:not(.compact-nav)').waitFor()
  await marker('mode').locator('button').last().click()
  await marker('mode').locator('button:nth-child(2)[aria-pressed=true]').waitFor()
}
async function tool(name) {
  const target = marker('tool-' + name)
  if (!await target.isVisible()) {
    const more = main.locator('.text-more:visible').first()
    if (await more.isVisible()) await more.click()
  }
  await target.click()
  await page.waitForFunction(page => history.state?.page === page, name)
  await settle()
}
async function done(kind, timeout=60000) {
  const deadline = Date.now() + timeout
  let job
  while (Date.now() < deadline) {
    const list = (await state()).jobs
    job = job ? list.find(j => j.id === job.id) : list.find(j => j.kind === kind && !seen.has(j.id) &&
      !(kind === 'distill_cache' && j.params.plan_only))
    if (job && !['queued','running'].includes(job.status)) {
      seen.add(job.id)
      assert.equal(job.status, 'completed', kind + ' · ' + (job.error || job.status))
      assert.equal(job.device, 'cpu')
      return await api('job', { id:job.id })
    }
    await delay(240)
  }
  throw Error(kind + ' did not finish in time, status ' + (job?.status || 'missing'))
}
async function trained(job, label, expected) {
  const info = await api('history', { id:job.id })
  const { step, tokens, metrics, item_id } = job.result
  assert.equal(step, expected)
  assert.ok(tokens > 0 && Number.isFinite(metrics.loss))
  assert.ok(info.metrics.length > 0 && info.checkpoints.length >= 2)
  const model = (await state()).items.find(i => i.id === item_id && i.kind === 'model')
  assert.ok(model && model.meta.parameters > 0)
  const checkpoint = await realpath(job.result.checkpoint)
  assert.ok(checkpoint.startsWith(path.join(base,'library') + path.sep))
  const manifest = JSON.parse(await readFile(path.join(checkpoint, 'manifest.json'), 'utf8'))
  assert.equal(manifest.step, expected)
  assert.equal(manifest.tokens, tokens)
  assert.ok('trainer.safetensors' in manifest.files && !('trainer.pt' in manifest.files))
  const hash = async name => createHash('sha256').update(await readFile(path.join(checkpoint,name))).digest('hex')
  assert.equal(await hash('model.safetensors'), manifest.files['model.safetensors'])
  if (label === 'LoRA') {
    assert.ok(manifest.trainable > 0 && manifest.trainable < manifest.parameters)
    assert.equal(await hash('adapter.safetensors'), manifest.files['adapter.safetensors'])
    assert.equal(manifest.files['model.safetensors'], measured.base.digest)
  } else if (label === 'full') {
    assert.equal(manifest.trainable, manifest.parameters)
    assert.notEqual(manifest.files['model.safetensors'], measured.base.digest)
  }
  measured[label] = { step, tokens, loss:metrics.loss, validation:metrics.val_loss,
    metrics:info.metrics.length, checkpoints:info.checkpoints.length, parameters:model.meta.parameters,
    trainable:manifest.trainable, digest:manifest.files['model.safetensors'] }
  console.log('measured', label, measured[label])
  return model
}
async function tune(original, mode, label, previous) {
  section('fine-tune ' + label)
  await tool('tune')
  const chooser = main.locator('select').filter({ has:page.locator('option[value="' + original.id + '"]') }).first()
  await chooser.waitFor()
  if (previous) {
    const first = await chooser.inputValue()
    await chooser.locator('option[value="' + previous.id + '"]').waitFor({ state:'attached' })
    assert.equal(await chooser.inputValue(), first, 'The selected base changed during a queue refresh')
  }
  if (await chooser.inputValue() !== original.id) {
    await chooser.selectOption(original.id)
    await page.waitForFunction(id => history.state?.target === id, original.id)
  }
  await field('Название версии').fill('Посылки · ' + label)
  await field('Режим').selectOption(mode)
  assert.equal(await field('Устройство').inputValue(), 'cpu')
  await field('Число шагов').fill('4')
  await field('Потоки CPU').fill('1')
  await main.locator('summary').filter({hasText:'Проверка и контрольные точки'}).click()
  await field('Проверка, каждые N шагов').fill('2')
  await field('Пакетов для проверки').fill('1')
  await field('Сохранять каждые N шагов').fill('2')
  await page.keyboard.press('Tab')
  await main.locator('.plan-readings[aria-busy=false]').waitFor()
  await capture('tune-' + label)
  assert.equal(await chooser.inputValue(), original.id)
  await click('Начать дообучение')
  const job = await done('train')
  assert.equal(job.params.base, original.id)
  assert.equal(job.params.train.mode, mode)
  assert.equal(job.params.train.threads, 1)
  const version = await trained(job, label, 4)
  assert.notEqual(version.id, original.id)
  return version
}
async function compare(first, second) {
  section('compare answers')
  await tool('test')
  await field('Версия 1').selectOption(first.id)
  await field('Версия 2').selectOption(second.id)
  await click('Параметры генерации')
  await field('Новых токенов', dialog).fill('12')
  await field('Температура', dialog).fill('0')
  await button('Применить', dialog).click()
  await field('Общий запрос').fill(examples[0].question)
  await click('Сравнить ответы')
  const job = await done('arena')
  await click('Раскрыть модели')
  const cards = main.locator('.arena-cards > .panel')
  await cards.nth(1).waitFor()
  assert.equal(await cards.count(), 2)
  assert.deepEqual(new Set(job.params.models.map(m => m.model)), new Set([first.id, second.id]))
  const answers = job.result.answers
  assert.deepEqual(new Set(answers.map(answer => answer.model)), new Set([first.id, second.id]))
  measured.arena = answers.map(({ input_tokens, output_tokens, tps, ttft_ms, truncated }) => {
    assert.ok(input_tokens > 0 && output_tokens > 0 && tps > 0 && ttft_ms >= 0)
    assert.equal(truncated, 0)
    return { input_tokens, output_tokens, tps, ttft_ms }
  })
  assert.ok((await cards.allInnerTexts()).some(t => t.includes(first.name)))
  assert.ok((await cards.allInnerTexts()).some(t => t.includes(second.name)))
  await cards.first().evaluate(el => el.scrollIntoView({block:'center', behavior:'instant'}))
  await page.locator('.toast').first().waitFor({state:'hidden'})
  await shot('comparison')
  await page.locator('button.locale:visible').click()
  await page.waitForFunction(()=>document.documentElement.lang==='en')
  assert.equal(await cards.count(), 2)
  await shot('comparison-en')
  await page.locator('button.locale:visible').click()
  await page.waitForFunction(()=>document.documentElement.lang==='ru')
}
async function knowledge(dataset) {
  section('hybrid knowledge retrieval')
  await tool('knowledge')
  await field('Название базы').fill('Маршруты · поиск')
  await field('Датасет').selectOption(dataset.id)
  await field('Способ поиска').selectOption('hybrid')
  await click('Создать индекс')
  const job = await done('build_index')
  await click('Проверить поиск')
  const query = examples[0].question
  await field('Запрос к базе знаний').fill(query)
  await click('Найти')
  await button('Открыть документ').waitFor()
  const result = await api('retrieve', { knowledge:job.result.item_id, query, options:{mode:'hybrid',limit:5} })
  assert.ok(result.items.some(row => row.text.includes(examples[0].answer)))
  measured.retrieval = { hits:result.items.length }
  await shot('retrieval')
  await click('Открыть документ')
  await dialog.getByText(/Рязань/).first().waitFor()
  await page.keyboard.press('Escape')
  await click('Открыть чат с базой')
  await main.getByText(/^Короткий контекст ограничивает/).waitFor()
  await field('Сообщение').fill(query)
  await click('Отправить')
  const generation = await done('generate')
  const { sources:citations, grounding, truncated, input_tokens, context } = generation.result
  assert.ok(citations.length > 0 && citations.length === grounding.included)
  assert.equal(truncated, 0)
  assert.equal(context, 64)
  assert.equal(grounding.reply_tokens, context - input_tokens)
  assert.ok(grounding.reply_tokens >= 8)
  assert.ok(citations[0].text.includes(query) && citations[0].text.includes(examples[0].answer))
  for (const citation of citations) {
    assert.equal(citation.dataset_id, dataset.id)
    assert.equal(citation.knowledge, job.result.item_id)
    const records = await api('documents', { dataset:dataset.id, filters:{id:citation.doc_id} })
    const doc = records.items[0]
    assert.equal(citation.source, doc.source)
    assert.equal(citation.position, doc.position)
    assert.equal(citation.text, doc.text.slice(citation.start, citation.end))
  }
  measured.retrieval = { ...measured.retrieval, ...grounding, input_tokens, context }
  await button('Повторить').waitFor({timeout:60000})
  await main.getByText(/^Лимит ответа с учётом контекста/).waitFor()
  const sources = main.locator('.sources').first()
  await sources.locator('summary').click()
  await sources.getByText(/Рязань/).first().waitFor()
  assert.ok(await main.locator('.message.answer').count() >= 1)
  await checkChatLayout()
  await sources.evaluate(el => el.scrollIntoView({block:'nearest', behavior:'instant'}))
  await shot('retrieval-chat')
  await sources.getByRole('button').first().click()
  await dialog.getByText(/Рязань/).first().waitFor()
  await shot('retrieval-document')
  await page.keyboard.press('Escape')
  await checkChatNavigation()
}
async function distill(student, teacher) {
  section('local teacher')
  await tool('distill')
  const tab = name => main.locator('.ds-nav button').filter({hasText:name}).first().click()
  const wait = () => main.locator('.ds-active').waitFor({ state:'hidden',timeout:60000 })
  await main.locator('.ds-machine').waitFor()
  if (await button('Создать').count()) await click('Создать')
  await field('Модель-ученик').selectOption(student.id)
  await tab('Учителя')
  await click('Создать профиль')
  await field('Модель из библиотеки').selectOption(teacher.id)
  await field('Название профиля').fill('Маршруты · локальный учитель')
  await field('Предел ответа').fill('8')
  await field('Температура').fill('0')
  await field('Потоки CPU').fill('1')
  await click('Сохранить профиль')
  await click('Проверить подключение')
  await done('distill_probe')
  await wait()
  await capture('teacher')
  await click('Выбрать учителем')
  await field('Название эксперимента').fill('Передача правил сортировки')
  await field('Чему научить ученика').fill('Подбирать цвет ящика по городу назначения. Отвечать одним цветом.')
  await tab('Программа')
  // Four distinct question templates, destinations and products. Repeated
  // templates are intentionally screened out by the near-duplicate filter.
  const fixed = [0,57,122,187].map(i => examples[i])
  await field('По одному вопросу').fill(fixed.map(e => e.question + ' ||| ' + e.answer).join('\n'))
  await click('Использовать только эти вопросы')
  await tab('Обзор')
  assert.equal(await field('Всего заданий').inputValue(), '4')
  await field('Условия использования').check()
  await click('Сохранить программу')
  await main.getByText('Программа готова', {exact:false}).first().waitFor()

  section('teacher examples and reference review')
  await tab('Генерация')
  await click('Запустить генерацию')
  await done('distill_generate')
  await wait()
  await tab('Проверка')
  await click('Все 4')
  const list = main.locator('.ds-list button')
  await list.nth(3).waitFor()
  let corrected = 0
  for (let i=0; i<fixed.length; i++) {
    await list.nth(i).click()
    await text('Эталон · ' + fixed[i].answer).waitFor()
    if (!await button('Принять').isEnabled() || !await text('Проверено по правилу').isVisible()) {
      await click('Исправить')
      await field('Реплика 2').fill(fixed[i].answer)
      await click('Сохранить и проверить')
      await text('Проверено по правилу').waitFor()
      corrected++
    }
  }
  measured.teacher = { generated:fixed.length, corrected }
  await click('Принять проверенные по эталону')
  await main.locator('.ds-totals strong').filter({hasText:'4 / 4'}).waitFor()
  await shot('teacher-review')
  await click('Собрать набор и копию')
  await done('distill_pack')
  await wait()
  await click('К обучению')
  section('distillation from logits')
  await field('Шаги').fill('4')
  await field('Интервал точек').fill('2')
  await field('Цель обучения').selectOption('logits')
  await click('Рассчитать кэш')
  await main.getByRole('button', {name:/^Сохранить кэш ·/}).click()
  const cache = await done('distill_cache')
  await wait()
  await main.getByText('Кэш проверен', {exact:false}).first().waitFor()
  await shot('distillation-cache')
  await click('Обучить копию')
  const job = await done('train')
  await wait()
  await button('Сравнить ответы').waitFor()
  assert.equal(job.params.train.objective, 'logits')
  assert.ok(cache.result.verified && !cache.params.plan_only)
  const { kl_loss, ce_loss, supervised_tokens } = job.result.metrics
  assert.ok(Number.isFinite(kl_loss) && Number.isFinite(ce_loss))
  assert.equal(supervised_tokens, cache.result.supervised_tokens)
  assert.ok(supervised_tokens > 0 && cache.result.cache_data_bytes > 0)
  assert.notEqual(cache.result.teacher_hash, cache.result.student_hash)
  await trained(job, 'distilled', 4)
  assert.notEqual(measured.distilled.digest, measured.base.digest)
  measured.distilled = { ...measured.distilled, kl_loss, ce_loss, supervised_tokens,
    cache_data_bytes:cache.result.cache_data_bytes }
  await capture('distillation-result')
}
try {
  section('bundled CPU training')
  await size(1672, 941)
  await marker('topic-language').click()
  await marker('language-start').click()
  const starter = await done('train', 90000)
  const original = await trained(starter, 'base', 300)
  await marker('language-chat').waitFor({timeout:45000})
  await capture('base')
  const dataset = (await state()).items.find(i => i.id === starter.params.sources[0].id)
  assert.ok(dataset && dataset.kind === 'dataset')
  await marker('mode').locator('button').last().click()
  await marker('mode').locator('button:nth-child(2)[aria-pressed=true]').waitFor()
  if (focus === 'retrieval') await knowledge(dataset)
  else {
    const full = await tune(original, 'sft', 'full')
    if (!focus) {
      const lora = await tune(original, 'lora_sft', 'LoRA', full)
      await compare(full, lora)
      await knowledge(dataset)
    }
    await distill(original, full)
  }
  assert.deepEqual(errors, [])
  await writeFile(path.join(base, 'metrics.json'), JSON.stringify(measured, null, 2))
  console.log('text | PASS')
} catch(error) {
  await shot('failure').catch(()=>{})
  const summary = String(error.message).split('\n').slice(0,5).join(' ').replace(/([a-z]:[\\/]|Bearer |\btoken\b).*/i,'[masked]')
  console.error('text | FAIL |',stage,summary.slice(0,310), errors)
  process.exitCode = 1
} finally {
  await close()
}
