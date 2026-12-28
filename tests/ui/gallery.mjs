// Real app captures with only the bundled, licensed examples in a new library.
// No page content is injected, no example results are fabricated.
import assert from 'node:assert/strict'
import { setTimeout as wait } from 'node:timers/promises'
import path from 'node:path'
import { fresh, studio } from './desktop-harness.mjs'

const lang=process.argv[2]||'ru'
assert.ok(['ru','en'].includes(lang))
const base=await fresh('gallery-'+lang+'-',lang)
const {page,api,size,go,shot,marker,splash,errors,close,settle}=await studio(base)
console.log('Studio gallery',path.basename(base))
const main=page.locator('main')
const clean=async()=>{
  await page.mouse.move(2,2)
  await page.locator('.toast').first().waitFor({state:'hidden',timeout:12000})
  await settle()
  const check=await page.evaluate(()=>({
    paths: /([a-z]:[\\/]|^\\\\)/im.test(document.body.innerText),
    overflow:document.querySelector('main').scrollWidth-document.querySelector('main').clientWidth,
    broken:[...document.images].filter(el=>el.offsetWidth && (!el.complete||!el.naturalWidth)).length,
  }))
  assert.ok(!check.paths && check.overflow<2 && check.broken===0,JSON.stringify(check))
}
async function capture(name) {
  await clean()
  await shot(name)
}
const finish=async id=>{
  const end=Date.now()+65000
  while(Date.now()<end){
    const job=await api('job',{id})
    assert.ok(!['failed','interrupted','paused','stopped'].includes(job.status),'Task '+job.kind+' '+job.status)
    if(job.status==='completed')return job.result
    await wait(250)
  }
  throw Error('Run timeout')
}
try {
  assert.equal(await page.evaluate(()=>document.documentElement.lang),lang)
  await size(1672,941)
  await capture('welcome')
  await splash('splash',2830)
  await marker('topic-language').click()
  await marker('language-start').click()
  await marker('language-chat').waitFor({timeout:95000})
  const train=(await api('state')).jobs.find(j=>j.kind==='train')
  assert.ok(train.status==='completed' && train.result.step===300)
  console.log('Language',train.result.step,train.result.tokens)
  const name=lang==='en'?'Cats and dogs':'Кошки и собаки'
  const source=await api('submit',{name,kind:'vision_import',params:{demo:true,task:'classification',language:lang}})
  const dataset=(await finish(source.id)).item_id
  const job=await api('submit',{name,kind:'vision_train',params:{dataset,train:{device:'cpu',threads:2,epochs:3,size:64,batch_size:8}}})
  const result=await finish(job.id)
  assert.ok(result.item_id)
  await go('home')
  await page.locator('.home-recent img.pet-preview').last().waitFor()
  await page.locator('.home-recent img[src$="parcel.jpg"]').waitFor()
  assert.equal(await page.locator('.home-recent .project-entry').count(),2)
  await page.locator('.home-recent .project-badge.completed').nth(1).waitFor()
  await capture('home')
  await go('projects')
  await main.locator('.project-badge.completed').nth(1).waitFor()
  await capture('projects')
  await go('lessons')
  await main.locator('.lesson-item').first().waitFor()
  await capture('lessons')
  await go('settings')
  await main.locator('.system-tools').waitFor()
  await capture('settings')
  await api('interface',{theme:'light'})
  await page.waitForFunction(()=>document.documentElement.dataset.theme==='light')
  await go('home')
  await page.locator('.home-recent img.pet-preview').last().waitFor()
  await capture('light')
  await size(1280,800,1.25)
  await capture('compact')
} catch(error) {
  await shot('failed').catch(()=>{})
  console.log('Errors',errors)
  throw error
} finally {
  await close()
}
assert.deepEqual(errors,[])
