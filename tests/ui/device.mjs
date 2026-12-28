import assert from 'node:assert/strict'
import { session } from './session.mjs'

// Replays the local state with two hardware edge cases. It never submits work.
await session('device',async ({page,main,button,open,shot,heading,dialog,api,go,size})=>{
  let attached=true
  let cpuOnly=true
  const state=await api('state')
  const jobs=state.jobs.length
  await page.route('**/api/state',async route=>{
    state.hardware.cpu_only=cpuOnly
    state.hardware.gpus=attached?[{name:'GPU',index:0,blocked:null,training_blocked:cpuOnly?'Только CPU · тест':null,free:8*2**30,total:8*2**30}]:[]
    state.hardware.gpu_blocked=null
    await route.fulfill({json:state})
  })
  await page.reload()
  await heading('Новый проект').waitFor()
  await go('settings')
  await button('Ресурсы').click()
  await main.getByText('Только CPU · тест').first().waitFor()
  assert.equal(await main.getByRole('button',{name:/Выбрать CUDA/}).count(),0)
  assert.equal(await main.locator('select option[value="cuda:0"]').first().isDisabled(),true)
  await shot('cpu-blocked')
  const guide=page.getByTestId('cuda-guide')
  await button('Как подключить CUDA').first().click()
  await guide.waitFor()
  assert.match(await guide.innerText(),/2,26 ГБ/)
  await page.keyboard.press('Escape')
  await guide.waitFor({state:'hidden'})
  await open('Оборудование')
  assert.ok(await button('Проверить GPU').isDisabled())
  await button('Как подключить CUDA').click()
  await guide.waitFor()
  for(const [lang,width,height] of [['ru',1440,940],['en',960,580],['ru',800,510]]){
    await size(width,height)
    const locale=await page.evaluate(()=>document.documentElement.lang)
    if(lang!==locale){
      await page.keyboard.press('Escape')
      await page.locator('button.locale:visible').click()
      await page.waitForFunction(l=>document.documentElement.lang===l,lang)
      await button(lang==='ru'?'Как подключить CUDA':'How to add CUDA').click()
    }
    const text=await guide.innerText()
    for(const word of ['NVIDIA CUDA 13.2','cuDNN','FP32',lang==='ru'?'2,26 ГБ':'2.26 GB',
      lang==='ru'?'10 ГиБ':'10 GiB',lang==='ru'?'Настройки → Ресурсы':'Settings → Resources'])assert.ok(text.includes(word),word)
    assert.ok(await dialog.evaluate(el=>el.clientWidth>=el.scrollWidth-1))
    await shot('cuda-help-'+lang+'-'+width)
  }
  await page.keyboard.press('Escape')
  await size(1440,960)
  cpuOnly=false
  await page.reload()
  await heading('Оборудование').waitFor()
  assert.ok(await button('Проверить GPU').isEnabled())
  await button('Как выбрать GPU или CPU').click()
  assert.doesNotMatch(await guide.innerText(),/2,26 ГБ/)
  await page.keyboard.press('Escape')
  await go('settings')
  cpuOnly=true
  attached=false
  await page.reload()
  await heading('Настройки').waitFor()
  await button('Ресурсы').click()
  assert.equal(await main.locator('select option[value="cuda:0"]').count(),0)
  await main.getByText(/Устройство CUDA не обнаружено/).waitFor()
  assert.equal(await button('Как подключить CUDA').count(),0)
  await page.unroute('**/api/state')
  assert.equal((await api('state')).jobs.length,jobs)
  await shot('cpu-only')
  await open('Мои модели')
  await button('Импорт').click()
  await button('Импортировать MyAI',dialog).click()
  await dialog.getByRole('heading',{name:'Импортировать MyAI'}).waitFor()
  await page.keyboard.press('Escape')
})
