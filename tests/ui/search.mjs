// UI coverage without calling any remote catalogue or downloading fixtures.
// The downloader and corrupted partial responses are exercised in test_data_web.py.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { session } from './session.mjs'

await session('catalog',async ({page,button,input,open,shot,main,size,api}) => {
  const testURL = 'https://example.org/corpus.txt'
  const hash = createHash('sha256').update('abc').digest('hex')
  const untrusted = '<img src="https://example.org/image" onerror="alert(1)">'
  const example = {id:'demo',name:'Открытые данные',provider:'url',url:testURL,license:'CC0',bytes:3}
  const files = [{path:'corpus.txt',url:testURL,bytes:3,sha256:null}]
  const lookups = []
  await page.route('**/api/search',async route=>{
    const params=route.request().postDataJSON()
    lookups.push(params.options.provider)
    await route.fulfill({json:{items:[{...example,provider:params.options.provider}],terms:[],warnings:[]}})
  })
  await page.route('**/api/source_info',async route=>{
    const source=route.request().postDataJSON().source
    await route.fulfill({json:{...source,samples:[untrusted],warnings:[],files:source.provider==='hf'?
      [{...files[0],sha256:hash},...Array.from({length:32},(_,i)=>({...files[0],path:String(i)+'.txt'}))]:files}})
  })
  await open('Поиск данных')
  await input('Источник').selectOption('url')
  await input('Открытая ссылка HTTPS').fill(testURL)
  await button('Проверить ссылку').click()
  await button('Подробнее').first().click()
  const checkbox = main.locator('.file-list input[type=checkbox]').first()
  await checkbox.waitFor()
  assert.equal(await main.locator('.sample-preview').textContent(),untrusted)
  assert.equal(await main.locator('.sample-preview img').count(),0)
  assert.ok(!await checkbox.isChecked())
  await checkbox.check()
  const consent = input('Я проверил условия')
  const enqueue = button('Добавить в очередь')
  const digest = input('SHA-256 · corpus.txt')
  await consent.check()
  assert.ok(await enqueue.isDisabled())
  await digest.fill('x'.repeat(64))
  assert.equal(await digest.getAttribute('aria-invalid'),'true')
  assert.ok(!await consent.isChecked())
  await digest.fill(hash)
  assert.ok(await enqueue.isDisabled())
  await consent.check()
  assert.ok(await enqueue.isEnabled())
  await shot('catalog')
  await button('Результаты поиска').click()
  await input('Источник').selectOption('hf')
  await input('Тема или задача').fill('Test catalogue')
  await input('Результатов').fill('5')
  await button('Найти').click()
  await button('Подробнее').first().click()
  await checkbox.check()
  await consent.check()
  assert.ok(await enqueue.isEnabled())
  await button('Следующая страница').click()
  await checkbox.check()
  assert.ok(await enqueue.isDisabled())
  await button('Предыдущая страница').click()
  await main.locator('.download-config button').filter({hasText:'Заполнить'}).click()
  await input('SHA-256 · 31.txt').waitFor()
  assert.ok(await input('SHA-256 · 31.txt').evaluate(el=>el===document.activeElement))
  await size(740,640)
  await shot('catalog-compact')
  assert.deepEqual(lookups,['url','hf'])
  assert.deepEqual((await api('state')).jobs,[])
})
