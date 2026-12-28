import assert from 'node:assert/strict'
import { session } from './text-fixtures.mjs'
import { targets } from './targets.mjs'

// Exercise all three objectives before checking their actual monitor fields.
await session('targets-monitor',async ui => {
  await targets(ui)
  const { open,input,main,button,shot,heading } = ui
  const state = await ui.state()
  await open('Обучение')
  for (const objective of ['logits','topk','dpo']) {
    const job = state.jobs.find(j => j.kind === 'train' && j.status === 'completed' && j.params.train.objective === objective)
    assert.ok(job,'Нет готового эксперимента ' + objective)
    await input('Выберите эксперимент').selectOption(job.id)
    const metric = objective === 'dpo' ? 'reward_margin' : objective === 'logits' ? 'kl_loss' : 'tail_mass'
    await input('Метрика графика').selectOption(metric)
    await button('К дистилляции').first().waitFor()
    assert.match(await main.innerText(),objective === 'dpo' ? /Верный выбор/ : /Ошибка CE/)
    await shot('train-' + objective)
  }
  await button('Карточка эксперимента').click()
  await heading('Эксперименты').waitFor()
  await button('Настройки дистилляции').waitFor()
  assert.equal(await button('Подбор параметров').count(),0)
  await button('Настройки дистилляции').click()
  await heading('Дистилляция').waitFor()
})
