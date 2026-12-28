// Real CPU training in disposable Electron profiles. The second launch is intentional.
import assert from 'node:assert/strict'
import path from 'node:path'
import {setTimeout as wait} from 'node:timers/promises'
import {fresh, root, studio} from './desktop-harness.mjs'

const base=await fresh('recovery-')
console.log('UI recovery',path.basename(base))
const input=path.join(root,'examples','routes-ru.jsonl')
const name='Проверка очереди'
const chain=(name,steps,guided=true)=>({
  name, paths:[input], train:{device:'cpu',threads:1,mode:'sft',lr:.001,
    steps,log_interval:2,save_interval:80,eval_interval:80,batch_size:4,warmup_steps:3},
  prep:{near_dedup:false,val_pct:12,test_pct:12},vocab_size:384,seconds:45,preset:'tiny',
  benchmark:false,report:true,guided,
})
let phase='first launch', train, paused, first
async function exercise(action){
  const ui=await studio(base)
  const {page,api,errors,shot}=ui
  const main=page.locator('main')
  const button=(name,scope=main)=>scope.getByRole('button',{name,exact:true})
  const poll=async(act,ready,timeout=30000)=>{
    const deadline=Date.now()+timeout
    do{
      const data=await act()
      const result=ready(data)
      if(result)return result
      await wait(140)
    }while(Date.now()<deadline)
    throw Error('Timed out in '+phase)
  }
  const state=ready=>poll(()=>api('state'),s=>{
    const failed=s.jobs.find(j=>j.status==='failed')
    assert.ok(!failed,'Unexpected failed task '+failed?.kind)
    return ready(s)
  },65000)
  try{
    await ui.size(1672,941)
    await action({...ui,main,button,poll,state})
  }catch(e){
    await shot('failed').catch(()=>{})
    const s=await api('state').catch(()=>null)
    console.error('Failure in',phase,s?.jobs.map(j=>[j.kind,j.status,j.latest.step]))
    throw e
  }finally{await ui.close()}
  assert.deepEqual(errors,[])
}

await exercise(async({go,api,main,button,shot,state,marker,poll})=>{
  phase='pause dispatch'
  await go('queue')
  await button('Приостановить очередь').click()
  await button('Продолжить очередь').waitFor()
  first=await api('pipeline_new',chain(name,450))
  assert.ok(first.guided)
  const s=await api('state')
  assert.equal(s.queue_paused,true)
  assert.equal(s.jobs.length,0)
  await button('Продолжить очередь').click()
  phase='live home progress'
  await go('home')
  train=await state(s=>s.jobs.find(j=>j.kind==='train'&&j.status==='running'))
  assert.equal(train.guided,first.id)
  assert.equal(train.device,'cpu')
  const live=main.locator('.active-task').filter({hasText:train.name})
  await live.locator('button').first().waitFor()
  await shot('home-live')
  await live.locator('button').first().click()
  phase='manual save'
  await main.locator('.study-graph [role=slider]').waitFor()
  await button('Сохранить точку').click()
  const history=()=>api('history',{id:train.id,limit:800})
  await poll(history,h=>h.checkpoints.some(cp=>cp.manual))
  phase='pause on a step'
  await button('Пауза').click()
  await button('Продолжить').waitFor({timeout:15000})
  paused=await state(s=>s.jobs.find(j=>j.id===train.id&&j.status==='paused'))
  assert.ok(paused.result.step>0 && paused.result.step<450)
  assert.ok((await history()).checkpoints.some(cp=>cp.step===paused.result.step))
  assert.equal(await marker('guide-test').isDisabled(),true)
  await shot('paused')
  console.log('Paused step',paused.result.step)
})
await exercise(async({go,api,page,main,button,state,marker,shot})=>{
  phase='restart and quick resume'
  const project=main.locator('.project-entry').filter({hasText:name})
  const resume=project.locator('button[title="Продолжить обучение"]')
  await resume.waitFor()
  const before=await api('state')
  assert.equal(before.jobs.find(j=>j.id===train.id).status,'paused')
  await shot('resume-on-home')
  await resume.click()
  await state(s=>s.jobs.find(j=>j.id===train.id&&j.status==='running'))
  await project.locator('.open-project').click()
  await page.waitForFunction(id=>history.state.target==='guided/'+id,first.id)
  await main.locator('.study-main').waitFor()
  phase='chart navigation and telemetry'
  await marker('chart-open').click()
  const cursor=page.locator('dialog[open] [role=slider]').first()
  await cursor.waitFor()
  await cursor.press('Home')
  assert.equal(await cursor.getAttribute('aria-valuenow'),'1')
  await cursor.press('ArrowRight')
  assert.equal(await cursor.getAttribute('aria-valuenow'),'2')
  await cursor.press('End')
  await page.keyboard.press('Escape')
  await main.locator('.study-telemetry .readings').first().waitFor()
  const telemetry=main.locator('.study-telemetry')
  await telemetry.getByText('Не используется',{exact:true}).waitFor()
  assert.equal(await telemetry.getByText('Температура GPU',{exact:true}).count(),0)
  const selector=main.getByLabel('Показатель графика',{exact:true})
  const fields=await selector.locator('option').evaluateAll(options=>options.map(o=>o.value))
  assert.ok(['cpu_util','process_ram','ram_used','lr'].every(x=>fields.includes(x)))
  assert.ok(!['gpu_util','vram_used','temperature'].some(x=>fields.includes(x)))
  await selector.selectOption('cpu_util')
  assert.match(await main.locator('.study-graph-head strong').textContent(),/%$/)
  await selector.selectOption('process_ram')
  assert.match(await main.locator('.study-graph-head strong').textContent(),/ГиБ$/)
  await selector.selectOption('loss')
  await shot('resumed')
  phase='completion and history'
  const finished=await state(s=>s.jobs.find(j=>j.id===train.id&&j.status==='completed'))
  assert.equal(finished.attempt,2)
  assert.equal(finished.result.step,450)
  const history=await api('history',{id:train.id,limit:800})
  const end=history.metrics.at(-1)
  assert.ok(history.warnings.some(w=>w.includes('шаг '+paused.result.step)))
  assert.equal(end.step,450)
  assert.equal(end.eta,0)
  for(const key of ['elapsed','step','epoch','lr','ram_used','process_ram','cpu_util','loss','val_loss'])
    assert.ok(Number.isFinite(end[key]),key)
  assert.ok(history.metrics.some(m=>m.eta>0)&&history.hardware.length>0)
  assert.equal(new Set(history.metrics.map(m=>m.step)).size,history.metrics.length)
  console.log('Run',end.step,'metrics',history.metrics.length,'points',history.checkpoints.length,'device samples',history.hardware.length)
  await page.waitForFunction(()=>!document.querySelector('[data-learn="guide-test"]')?.disabled)
  const finish=button('Завершить отчёт')
  if((await api('pipeline_list')).items[0].status==='paused')await finish.click()
  await main.locator('.study-telemetry summary').click()
  await telemetry.getByText('Не используется',{exact:true}).waitFor()
  await shot('restored')
  await marker('guide-test').click()
  await marker('guide-question').waitFor()
  await go('queue')
  await main.locator('[data-job="'+train.id+'"]').click()
  await button('Открыть пошаговый проект').click()
  await main.locator('.study-main').waitFor()
  phase='compare two real runs'
  await api('pipeline_new',chain('Второй запуск',32))
  await state(s=>s.jobs.filter(j=>j.kind==='train'&&j.status==='completed').length===2)
  await go('projects')
  await main.getByText('Сравнение запусков',{exact:true}).first().click()
  const metric=main.getByLabel('Метрика',{exact:true})
  await metric.selectOption('lr')
  await main.locator('.signal [role=slider]').waitFor()
  assert.equal(await main.locator('.signal-head button[aria-pressed=true]').count(),2)
  await metric.selectOption('loss')
  const panel=main.locator('.signal')
  await panel.getByRole('slider').press('Home')
  assert.equal(await panel.getByRole('slider').getAttribute('aria-valuenow'),'1')
  await shot('comparison')
  assert.equal((await api('pipeline_list')).items.find(p=>p.id===first.id).status,'completed')
})
console.log('Queue, pause, reopen, chart and comparison passed')
