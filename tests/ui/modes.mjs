// Exercise real desktop controls in a clean library. Only the two built-in
// data preparation jobs run. No model or external service is required.
import assert from 'node:assert/strict'
import { fresh, studio } from './desktop-harness.mjs'

const base = await fresh('modes-', 'ru')
const { api, page, errors, close, marker, settle, size, go } = await studio(base)
const optimizer = page.locator('select:has(option[value="adamw"]):has(option[value="sgd"])')
async function switchMode(pro) {
  const button = marker('mode').locator('button').nth(pro ? 1 : 0)
  await button.click()
  await page.waitForFunction(pro => document.querySelectorAll('[data-learn="mode"] button')[pro ? 1 : 0]
    ?.getAttribute('aria-pressed') === 'true', pro)
  await settle()
  assert.equal(Boolean((await api('state')).settings.expert), pro)
}
async function checkForm(topic) {
  assert.equal(await optimizer.count(), 0)
  await switchMode(true)
  await optimizer.waitFor()
  assert.equal(await optimizer.inputValue(), 'adamw')
  await optimizer.selectOption('sgd')
  await switchMode(false)
  assert.equal(await optimizer.count(), 0)
  await switchMode(true)
  await optimizer.waitFor()
  assert.equal(await optimizer.inputValue(), 'sgd')
  await optimizer.selectOption('adamw')
  await switchMode(false)
  console.log(topic, 'Pro exposed a working optimizer and retained its setting')
}
try {
  await size(1440,940)
  await switchMode(false)
  await marker('topic-language').click()
  const tools=page.locator('.text-tools [data-learn]')
  await tools.first().waitFor()
  const basic=await tools.count()
  await switchMode(true)
  const advanced=await tools.count()
  assert.ok(basic>0 && advanced>basic)
  await switchMode(false)
  assert.equal(await tools.count(),basic)
  console.log('Language tools in Basic and Pro:',basic,advanced)
  await go('home')
  await marker('topic-vision').click()
  await page.getByRole('button',{name:'Учебный пример'}).click()
  await marker('vision-import').click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:60000})
  await page.locator('.v-source-grid [data-learn="step-2"]').click()
  await marker('vision-start').waitFor()
  await checkForm('Recognition')
  await go('home')
  await page.locator('button.locale:visible').click()
  await page.waitForFunction(()=>document.documentElement.lang==='en')
  await marker('topic-imaging').click()
  await marker('imaging-import').click()
  await marker('imaging-settings').waitFor({timeout:60000})
  await marker('imaging-settings').click()
  await marker('imaging-start').waitFor()
  await checkForm('Image generation')
  const jobs = (await api('state')).jobs
  assert.deepEqual(jobs.map(x=>x.kind).sort(), ['imaging_import','vision_import'])
  assert.ok(jobs.every(x=>x.status==='completed'))
  assert.deepEqual(errors,[])
} finally {
  await close()
}
