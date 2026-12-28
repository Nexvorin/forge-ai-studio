// Disposable, offline fixtures for the advanced text tools. The only model
// source is training performed on CPU in this freshly created library.
import assert from 'node:assert/strict'
import { cp, readFile, realpath, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { build, fresh, root, studio } from './desktop-harness.mjs'

const routes = {
  'Мои модели':'models', 'Датасеты':'datasets', 'Языковые модели':'language', 'Чат':'chat',
  'Эксперименты':'experiments', 'Эволюция модели':'evolution', 'Обучение':'train',
  'Тестирование':'test', 'Дистилляция':'distill', 'База знаний':'knowledge',
}

async function populate({base, api, stamp, run},kind) {
  const corpus = path.join(base,'tmp','dialogues.jsonl')
  const rows = [
    {question:'Что такое токен?', answer:'Токен — это единица текста с номером в словаре.'},
    {question:'Зачем нужен словарь?', answer:'Он сопоставляет фрагменты текста с числами.'},
  ]
  const starter = await readFile(path.join(root,'examples','routes-ru.jsonl'),'utf8')
  await writeFile(corpus,rows.map(row=>JSON.stringify(row)).join('\n')+'\n'+starter,'utf8')
  const prepared = await run('prepare','Диалоги '+stamp,{paths:[corpus],options:{near_dedup:false,val_pct:10,test_pct:10}})
  const dataset = prepared.result.item_id
  const tokenizer = await run('train_tokenizer','Словарь '+stamp,{dataset,options:{vocab_size:640,algorithm:'byte_bpe'}})
  const tokenizerId = tokenizer.result.item_id
  const config = (await api('presets',{vocab_size:tokenizer.result.vocab_size})).tiny
  assert.ok(config.width === 32 && config.layers === 2)
  config.context = 128
  const result = { dataset, tokenizer:tokenizerId, corpus }
  if (kind === 'editor') return result

  const train = {device:'cpu', threads:1, steps:12, batch_size:2, eval_interval:4, eval_batches:1,
    save_interval:4, sample_interval:4, sample_tokens:8,
    prompts:kind==='research' ? [rows[0].question] : []}
  const job = await run('train','Декодер '+stamp,{config,train,tokenizer:tokenizerId,sources:[{id:dataset}]})
  const model = job.result.item_id
  assert.ok(job.result.step === 12 && job.result.tokens > 0)
  Object.assign(result,{model,job})
  if (['distillation','targets','targets-monitor','research'].includes(kind)) {
    const adapter = kind === 'research'
    const name = adapter ? 'Адаптер '+stamp : 'Учитель '+stamp
    // The sample teacher is fine-tuned to answer instead of emitting an
    // immediate end-of-message token. No check question is used for training.
    const tuning = kind==='distillation'
      ? { steps:100, eval_interval:50, save_interval:50, batch_size:4, whole_examples:true, lr:.003 }
      : { steps:4, eval_interval:2, save_interval:2 }
    const copy = await run('train',name,{base:model,checkpoint:'last',
      train:{...train,...tuning,mode:adapter?'lora_sft':'sft',prompts:[]}})
    assert.ok(copy.result.step === tuning.steps && copy.result.item_id !== model)
    result.copy = copy.result.item_id
    result.copyJob = copy
  }
  return result
}

export async function session(name, action) {
  const source = process.argv.slice(2).find(a=>!a.startsWith('--'))
  assert.ok(!source || /^build-[a-f0-9]{32}$/.test(source))
  const base = await fresh(name+'-')
  const fixture = path.join(base,'dist')
  const dist = path.join(source ? path.join(build,'vision-test',source) : path.join(root,'frontend'),'dist')
  assert.equal(await realpath(dist),dist)
  await cp(dist,fixture,{recursive:true,force:false,errorOnExist:true})
  const ui = await studio(base,{fixture})
  const { page, marker, settle, api, close, errors } = ui
  const main = page.locator('main')
  const dialog = page.locator('dialog[open]')
  const button = (label,scope=main)=>scope.getByRole('button',{name:label,exact:true})
  const heading = label=>main.getByRole('heading',{name:label,level:1,exact:true})
  const input = (label,scope=main)=>scope.getByLabel(label).first()
  const stamp = String(Date.now()).slice(-7)
  const seen = new Set()
  const state = ()=>api('state')
  async function done(kind, id, timeout=60000) {
    for (const until=Date.now()+timeout; Date.now()<until; ) {
      const job = (await state()).jobs.find(j=>j.kind===kind && (id ? j.id===id : !seen.has(j.id)))
      if (job && !['queued','running'].includes(job.status)) {
        seen.add(job.id)
        assert.equal(job.status,'completed',kind+' · '+(job.error||job.status))
        assert.equal(job.device,'cpu')
        return api('job',{id:job.id})
      }
      await delay(240)
    }
    throw Error('Timeout waiting for '+kind)
  }
  const run = async(kind,name,params)=>done(kind,(await api('submit',{kind,name,params})).id)
  const open = async label=>{
    const route = routes[label]
    assert.ok(route,label)
    if (['datasets','models'].includes(route)) await ui.go(route)
    else {
      const tool = marker('tool-'+route)
      if (!await tool.isVisible()) {
        await ui.go('home')
        await marker('topic-language').click()
      }
      await tool.click()
    }
    await page.waitForFunction(route=>history.state?.page===route,route)
    await main.locator('h1').first().waitFor()
    await settle()
  }
  const shot = async label=>{
    await ui.shot(label+'-flow')
    const overflow = await main.evaluate(el=>el.scrollWidth-el.clientWidth)
    if (overflow>1) errors.push(label+' horizontal overflow '+overflow)
  }
  const env = {...ui,main,button,heading,input,open,dialog,shot,stamp,state,done,run}
  console.log('Offline CPU test',path.basename(base))
  try {
    await ui.size(1672,941)
    await page.emulateMedia({reducedMotion:'reduce'})
    await marker('mode').locator('button').last().click()
    await marker('mode').locator('button:nth-child(2)[aria-pressed=true]').waitFor()
    const sample = await populate(env,name)
    console.log('Prepared',name)
    await action({...env,sample})
    assert.deepEqual(errors,[])
    console.log('PASS',name)
  } catch(error) {
    await ui.shot('failure').catch(()=>{})
    const summary = String(error.message).split('\n').slice(0,5).join(' ').replace(/([a-z]:[\\/]|Bearer |\btoken\b).*/i,'[masked]')
    console.error(name,'FAIL',summary.slice(0,420),errors)
    process.exitCode = 1
  } finally {
    await close()
  }
}
