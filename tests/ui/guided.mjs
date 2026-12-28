// End to end from local files through training, a held-out prompt and portable export.
import { studio, fresh, root } from './desktop-harness.mjs'
import assert from 'node:assert/strict'
import path from 'node:path'
import {writeFile} from 'node:fs/promises'
const base=await fresh('guided-')
console.log('Guided test',path.basename(base))
const {size,shot,page,marker,api,close,errors,go,settle}=await studio(base)
const route=path.join(root,'examples','routes-ru.jsonl')
const plain=path.join(base,'tmp','weather.jsonl')
await writeFile(plain,Array.from({length:136},(_,i)=>JSON.stringify({text:'День '+(i+1)+'. В городе '+['Самаре','Казани','Туле'][i%3]+' '+['ясно','дождь','снег','ветрено','солнечно'][i%5]+'. Температура воздуха '+(i%29)+' градусов.'})).join('\n')+'\n')
const width=async()=>assert.equal(await page.evaluate(()=>document.querySelector('main').scrollWidth<=document.querySelector('main').clientWidth+2),true)
const changeLang=async lang=>{
  await page.locator('.locale:visible').click()
  await page.waitForFunction(lang=>document.documentElement.lang===lang,lang)
}
let step=0
async function train(useChat){
  const suffix=useChat?'sft':'text'
  step=1
  await go('home')
  await marker('topic-language').click()
  await marker('new-language').click()
  await page.locator('.guide-choice').waitFor()
  await page.locator('.guide-choice button').nth(useChat?0:1).click()
  await marker('guide-data').click()
  step=2
  await marker('guide-paths').fill(useChat?route:plain)
  await page.locator('.guide-hub input[maxlength="140"]').fill(useChat?'Сортировка посылок':'Наблюдения погоды')
  if(useChat){
    await changeLang('en')
    assert.equal(await marker('guide-paths').inputValue(),route)
    await marker('mode').locator('button').last().click()
    await page.locator('.text-tools button[data-learn="tool-distill"]').waitFor()
    assert.equal(await marker('guide-paths').inputValue(),route)
    await marker('mode').locator('button').first().click()
    await page.locator('.text-more').waitFor()
    await changeLang('ru')
  }
  await marker('guide-inspect').click()
  step=3
  await marker('guide-settings').waitFor()
  assert.equal(await marker('guide-settings').isEnabled(),true)
  await shot('review-'+suffix)
  await marker('guide-settings').click()
  step=4
  const p=id=>page.locator('[data-profile="'+id+'"]')
  const rows=page.locator('.guide-profiles .readings')
  for(const name of ['memory','balanced','quality','quick']){
    await p(name).click()
    await marker('guide-train').waitFor()
    assert.equal(await p(name).getAttribute('aria-pressed'),'true')
    console.log(name,await rows.first().locator('dd').first().textContent())
  }
  if(useChat){
    await shot('profiles')
    await changeLang('en')
    await shot('profiles-en')
    await size(640,620,2)
    await width()
    await shot('narrow')
    await size(1672,940)
    await changeLang('ru')
  }
  await marker('guide-train').click()
  step=5
  await page.locator('.guide-run .study-main').waitFor({timeout:45000})
  const test=marker('guide-test')
  await test.waitFor()
  await page.locator('.study-graph .signal-plot svg').first().waitFor({timeout:25000})
  await shot('monitor-'+suffix)
  await test.click({timeout:90000})
  step=6
  const ask=marker('guide-question')
  await ask.waitFor()
  await page.waitForFunction(()=>document.querySelector('[data-learn="guide-question"]').value.length>0,undefined,{timeout:6500})
  assert.ok((await ask.inputValue()).length>0)
  await marker('guide-send').click()
  await marker('guide-output').waitFor({timeout:25000})
  const output=await marker('guide-output').textContent()
  console.log(suffix,'output',JSON.stringify(output.slice(0,100)))
  await shot('result-'+suffix)
  await marker('guide-save').click()
  step=7
  await marker('guide-export').click()
  await page.locator('.guide-run .positive').filter({hasText:'Комплект проверен'}).waitFor({timeout:20000})
  await shot('export-'+suffix)
  const state=await api('state')
  const job=state.jobs.find(j=>j.kind==='train')
  assert.equal(job.params.train.mode,useChat?'sft':'pretrain')
  assert.equal(job.status,'completed')
  assert.ok(job.guided)
  console.log(suffix,'training',job.result.step,job.result.tokens,job.result.metrics.loss,job.result.metrics.val_loss)
  assert.ok(state.jobs.find(j=>j.kind==='export_model'&&j.params.model===job.result.item_id)?.result.verified)
  assert.ok(!state.jobs.some(j=>j.status!=='completed'))
  await go('projects')
  await page.locator('.project-entry .open-project').filter({hasText:job.name}).first().click()
  await page.waitForFunction(id=>history.state?.target==='guided/'+id,job.guided)
  await marker('guide-test').click()
  assert.equal(await marker('guide-output').textContent(),output)
  await marker('guide-save').click()
  await page.locator('.guide-run .positive').filter({hasText:'Комплект проверен'}).waitFor()
  assert.equal((await api('state')).jobs.length,state.jobs.length)
  await settle()
}
try{
  await size(1672,940)
  await train(true)
  await train(false)
  const state=await api('state')
  assert.equal(state.jobs.filter(j=>j.kind==='train').length,2)
}catch(e){
  await shot('failed').catch(()=>{})
  const latest=await api('state').catch(()=>null)
  console.log('failure at',step,'jobs',latest?.jobs.map(j=>j.kind+':'+j.status).join(','))
  throw e
}finally{
  await close()
  console.log('Observed',errors)
}
assert.deepEqual(errors,[])
