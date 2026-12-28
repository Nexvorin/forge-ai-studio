// An isolated desktop with short, single-thread CPU workloads. This exercises
// resource reporting and repeated teardown without a long-running stress test.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { session } from './text-fixtures.mjs'
import { build } from './desktop-harness.mjs'

const mb=value=>+(value/2**20).toFixed(2)
const percent=value=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:1}).format(value)+' %'
const normalize=value=>value.replace(/\s+/g,' ').trim()
async function readings(scope) {
  const values=await scope.locator('dl.readings > div').evaluateAll(rows=>rows.map(r=>[
    r.querySelector('dt').innerText,r.querySelector('dd').innerText
  ]))
  return Object.fromEntries(values.map(([key,value])=>[key,normalize(value)]))
}

async function until(fn,message,seconds=25) {
  const stop=Date.now()+seconds*1000
  while(Date.now()<stop) {
    const x=await fn()
    if(x)return x
    await delay(150)
  }
  throw Error('Timeout: '+message)
}

async function recover({api,base,go,main,button,shot}) {
  const source=path.join(base,'tmp','исправление')
  await mkdir(source)
  const {id}=await api('submit',{kind:'prepare',name:'Проверка чтения',params:{paths:[source]}})
  const attempt=number=>until(async()=>{
    const job=await api('job',{id})
    return job.attempt>=number && !['queued','running'].includes(job.status) && job
  },'import attempt '+number)
  await go('queue')
  await main.locator('[data-job="'+id+'"]').click()
  const details=main.locator('.task-summary')
  const error=details.getByRole('alert')
  const first=await attempt(1)
  assert.equal(first.status,'failed')
  assert.match(first.error,/Не найдено файлов поддерживаемых форматов/)
  assert.doesNotMatch(first.error,/Traceback|[A-Z]:[\\/]|Exception/)
  await error.waitFor()
  assert.equal(await error.innerText(),first.error)
  const help=details.locator('.notice-help')
  await help.locator('summary').press('Enter')
  assert.match(await help.innerText(),/небольшой исправный файл/)
  await shot('repeated-error')
  await button('Повторить',details).click()
  const second=await attempt(2)
  assert.equal(second.status,'failed')
  assert.equal(second.error,first.error)
  await button('Повторить',details).waitFor()
  await writeFile(path.join(source,'пример.txt'),'Это короткий учебный текст для повторной попытки локального импорта.','utf8')
  await button('Повторить',details).click()
  const final=await attempt(3)
  assert.equal(final.status,'completed',final.error)
  assert.ok(final.result.item_id && !final.error)
  await error.waitFor({state:'detached'})
  assert.equal(await help.count(),0)
  assert.equal(await button('Повторить',details).count(),0)
  return [first.status,second.status,final.status]
}

async function hardware({go,page,main}) {
  await go('settings')
  await page.locator('.system-tools button').nth(1).click()
  await main.locator('.hardware-system').waitFor()
}

async function telemetry(ui,job) {
  const {api,page,main,shot,button,done}=ui
  await hardware(ui)
  const workers=main.locator('.hardware-system [aria-label="Рабочие процессы студии"]')
  await workers.waitFor({timeout:20000})
  const active=await api('job',{id:job.id})
  assert.equal(active.status,'running')
  const system=await readings(main.locator('.hardware-system'))
  assert.match(system['Загрузка CPU'],/^\d+(,\d+)? %$/)
  assert.match(system['Сейчас занято'],/ГиБ \/ \d+/)
  assert.equal(system['Температура'],'Нет данных')
  const selected=await api('hardware',{seconds:300})
  const current=selected.current
  assert.ok(Number.isFinite(current.cpu.util))
  assert.ok(current.ram.used>0 && current.ram.used+current.ram.free===current.ram.total)
  assert.ok(current.cpu.processes.some(p=>p.ram>0))
  const card=current.gpus[0]
  if(card) {
    assert.equal(card.cuda_index,null,'CPU-only fixture unexpectedly exposes CUDA to workers')
    const gpu=await readings(main.locator('.gpu-card'))
    if(card.util!=null)assert.match(gpu['Загрузка'],/^\d+ %$/)
    if(card.used!=null)assert.match(gpu['Занято'],/иБ$/)
    if(card.temp!=null)assert.match(gpu['Температура'],/^\d+ °C$/)
    else assert.equal(gpu['Температура'],'Нет данных')
  }
  await workers.scrollIntoViewIfNeeded()
  await shot('active-workers')
  const views=['Загрузка','Память',...(card?.temp!=null?['Температура']:[])]
  for(const name of views) {
    await button(name).click()
    await main.locator('figure.signal [role=slider]').first().waitFor()
    const label=await main.locator('figure.signal [role=slider]').first().getAttribute('aria-valuetext')
    assert.ok(label && !/NaN|Infinity/.test(label))
    if(name==='Температура')assert.match(label,/°C/)
    if(name==='Память')assert.match(label,/ГиБ/)
  }
  const task=await done('train',job.id)
  const history=await api('history',{id:job.id,limit:600})
  assert.equal(history.metric_count,task.result.step)
  assert.ok(history.hardware.length>0)
  const samples=history.hardware.filter(h=>h.cpu.processes.some(p=>p.ram>0))
  assert.ok(samples.length>0)
  const {latest}=task
  assert.ok(Number.isFinite(latest.cpu_util) && latest.ram_used>0 && latest.process_ram>0)
  for(const k of ['temperature','vram_used','gpu_util','peak_vram_bytes','power','energy_kwh'])assert.equal(latest[k],null,k)
  assert.ok(history.metrics.some(m=>m.process_ram>0 && Number.isFinite(m.cpu_util)))
  assert.ok(history.metrics.every(m=>m.gpu_util==null && m.temperature==null && m.vram_used==null))
  const sample=samples.find(h=>h.cpu.processes.some(p=>p.util!=null))||samples[0]
  const worker=sample.cpu.processes.find(p=>p.util!=null)||sample.cpu.processes[0]
  const gpu=sample.gpus[0]
  const report={steps:task.result.step,workers:samples.length,systemSamples:history.hardware.length,
    cpu:sample.cpu.util,ramMiB:mb(sample.ram.used),processCpu:worker.util,processRamMiB:mb(worker.ram),
    gpu:gpu?.util??null,vramMiB:gpu?.used==null?null:mb(gpu.used),temperature:gpu?.temp??null,
    peakRamMiB:mb(Math.max(...history.metrics.map(m=>m.process_ram||0)))}
  console.log('Telemetry',JSON.stringify(report))
  await workers.waitFor({state:'detached',timeout:12000})
  assert.equal((await api('hardware',{seconds:300})).current.cpu.processes.length,0)
  await ui.open('Обучение')
  await main.getByLabel('Выберите эксперимент').selectOption(task.id)
  const panel=main.locator('.train-main')
  const selector=panel.getByLabel('Метрика графика')
  await selector.locator('option[value=cpu_util]').waitFor({state:'attached'})
  const data=await readings(panel)
  const step=history.metrics.at(-1)
  assert.equal(data['Загрузка CPU'],percent(step.cpu_util))
  assert.equal(data['Загрузка GPU'],'Не используется')
  assert.match(data['RAM процесса'],/иБ$/)
  assert.match(data['Оперативная память системы'],/иБ$/)
  assert.ok(!data['Температура GPU'])
  for(const metric of ['cpu_util','process_ram','ram_used']) {
    await selector.selectOption(metric)
    const slider=panel.locator('[role=slider]').first()
    await slider.waitFor()
    await slider.press('End')
    const description=await slider.getAttribute('aria-valuetext')
    assert.match(description,metric==='cpu_util'?/%/:/ГиБ/)
    assert.doesNotMatch(description,/NaN|Infinity/)
    if(metric==='cpu_util')assert.ok(normalize(description).endsWith(data['Загрузка CPU']))
  }
  assert.equal(await selector.locator('option[value=temperature],option[value=gpu_util],option[value=vram_used]').count(),0)
  await selector.selectOption('cpu_util')
  await page.locator('.toasts .toast').first().waitFor({state:'detached'})
  await shot('expert-cpu')
  return report
}

// Query only descendants of the newly launched QA process. Avoid command lines,
// paths, working sets or identifiers for any unrelated applications.
function serviceMemory(ui) {
  const tmp=path.join(ui.base,'tmp')
  const code=[
    'import psutil,sys',
    'rss=0',
    'for child in psutil.Process(int(sys.argv[1])).children(recursive=True):',
    '    try:',
    "        if child.name().lower().startswith('python'): rss += child.memory_info().rss",
    '    except psutil.Error: pass',
    'print(rss)'
  ].join('\n')
  const env={TEMP:tmp,TMP:tmp,USERPROFILE:path.join(ui.base,'profile'),CUDA_VISIBLE_DEVICES:'-1'}
  for(const name of ['SystemRoot','windir','PATH'])if(process.env[name])env[name]=process.env[name]
  const output=execFileSync(path.join(build,'venv','Scripts','python.exe'),['-I','-B','-c',code,String(ui.app.process().pid)],{
    env,cwd:ui.base,windowsHide:true,timeout:5000,encoding:'utf8'
  })
  return Number(output)>0?mb(Number(output)):null
}

async function measure(ui,session,home=true) {
  if(home)await ui.go('home')
  await ui.settle()
  await session.send('HeapProfiler.collectGarbage')
  const {metrics}=await session.send('Performance.getMetrics')
  const {documents,nodes,jsEventListeners}=await session.send('Memory.getDOMCounters')
  const used=metrics.find(x=>x.name==='JSHeapUsedSize').value
  const {backingStorageSize,embedderHeapUsedSize}=await session.send('Runtime.getHeapUsage')
  const {rss,privateSize}=await ui.app.evaluate(({app})=>app.getAppMetrics()
    .filter(p=>p.type==='Tab').reduce((m,p)=>({rss:m.rss+p.memory.workingSetSize,
      privateSize:m.privateSize+(p.memory.privateBytes||0)}),{rss:0,privateSize:0}))
  return {documents,nodes,listeners:jsEventListeners,heapMiB:mb(used),rendererMiB:mb(rss*1024),
    privateMiB:privateSize?mb(privateSize*1024):null,backingMiB:mb(backingStorageSize),nativeHeapMiB:mb(embedderHeapUsedSize),
    serviceMiB:serviceMemory(ui)}
}

async function cycle(ui) {
  const {go,open,page,main}=ui
  const visited=[]
  for(const view of ['queue','projects','datasets','models','hardware','Обучение','Эксперименты','Чат','Тестирование','home']) {
    const start=performance.now()
    if(view==='hardware')await hardware(ui)
    else if(/^[a-z]/.test(view))await go(view)
    else await open(view)
    if(view==='Обучение')await main.locator('.run-chart [role=slider]').first().waitFor()
    if(view==='Чат')await main.locator('.composer').waitFor()
    await ui.settle()
    assert.ok(!await page.locator('main [role=alert]:visible').count(),view+' retained an error')
    visited.push(Math.round(performance.now()-start))
  }
  return visited
}

async function navigation(ui,cdp) {
  const samples=[]
  const sample=async phase=>{
    const data={phase,...await measure(ui,cdp,false)}
    samples.push(data)
    console.log(JSON.stringify(data))
  }
  await ui.go('projects')
  await sample('start')
  const phases=['datasets','home','home','datasets','hardware','datasets','home','home']
  for(const phase of phases) {
    for(let i=0;i<8;i++){
      if(phase==='hardware')await hardware(ui)
      else await ui.go(phase)
      await ui.go('projects')
    }
    await sample(phase)
  }
  const first=samples[0],last=samples.at(-1)
  assert.ok(last.documents<=first.documents+1 && last.listeners<=first.listeners+60)
  assert.ok(last.nodes<=first.nodes+500 && last.heapMiB<first.heapMiB+8)
  await writeFile(path.join(ui.base,'navigation-memory.json'),JSON.stringify(samples,null,2))
}

// Separate chat form and locale lifetimes from workers and answer history.
// The memory notification affects only the disposable Chromium test session.
async function draftLifetime(ui,cdp) {
  const {page,button,dialog,input}=ui
  const results=[]
  const capture=async (phase,n)=>{
    const sample={phase,n,...await measure(ui,cdp,false)}
    results.push(sample)
    console.log(phase,n,sample.rendererMiB,sample.privateMiB,sample.heapMiB,sample.nodes,sample.listeners)
  }
  await ui.go('home')
  const count=(await ui.state()).jobs.length
  const illustrations=page.locator('.direction-card img')
  assert.equal(await illustrations.count(),2)
  await illustrations.evaluateAll(images=>Promise.all(images.map(im=>im.decode())))
  let repeated=0
  const record=req=>{
    if(/^\/art\/(?:fox|alpine)\.webp$/.test(new URL(req.url()).pathname))repeated++
  }
  page.on('request',record)
  await capture('initial',0)
  for(const phase of ['draft','options','translation','repeat']){
    for(let n=1;n<=12;n++){
      await page.keyboard.press('Control+n')
      await page.waitForFunction(()=>history.state?.target==='new'&&history.state?.page==='chat')
      if(phase==='options'){
        await button('Настройки диалога').click()
        await input('Новых токенов',dialog).fill(String(n+2))
        await button('Применить',dialog).click()
      }
      const prompt='Черновик '+n
      await input('Сообщение').fill(prompt)
      if(phase==='translation'){
        for(const lang of ['en','ru']){
          await page.locator('button.locale:visible').click()
          await page.waitForFunction(lang=>document.documentElement.lang===lang,lang)
          assert.equal(await ui.main.locator('.composer textarea').inputValue(),prompt)
        }
      }
      await ui.go('queue')
      await ui.go('projects')
      await ui.go('home')
      if(n%4===0)await capture(phase,n)
    }
  }
  await delay(5400)
  await capture('settled',0)
  page.off('request',record)
  assert.ok(await illustrations.evaluateAll(images=>images.every(im=>im.complete&&im.naturalWidth===1536)))
  assert.equal(repeated,0,'Bundled covers should survive remounting Home')
  console.log('Additional cover requests',repeated)
  await ui.shot('home-after-revisits')
  await cdp.send('Memory.simulatePressureNotification',{level:'critical'})
  await delay(1200)
  await capture('cache-reclaim',0)
  const state=await ui.state()
  assert.equal(state.jobs.length,count)
  assert.equal(state.chats.length,0)
  await writeFile(path.join(ui.base,'draft-lifetime.json'),JSON.stringify(results,null,2))
  const warm=results[1],last=results.at(-1)
  assert.ok(last.documents<=warm.documents+1&&last.listeners<=warm.listeners+60)
  assert.ok(last.nodes<=warm.nodes+500&&last.heapMiB<warm.heapMiB+8)
}

// Navigation-only samples cannot tell whether finished inference workers or
// the chat's 220 ms poll are retained when the user leaves during generation.
async function inferenceLifetime(ui,cdp) {
  const {page,api,state,done,dialog,input,button}=ui
  const measurements=[], timings=[]
  const queue=new Set()
  const started=Date.now()
  for(let n=0;n<12;n++){
    const prompt='Проверка очереди, пример '+(n+1)+' · $x^2$'
    await page.keyboard.press('Control+n')
    await page.waitForFunction(()=>history.state?.target==='new'&&history.state?.page==='chat')
    await button('Настройки диалога').click()
    await input('Новых токенов',dialog).fill(String(6+n))
    await button('Применить',dialog).click()
    await input('Сообщение').fill(prompt)
    if(n%2===0) {
      for(const lang of ['en','ru']){
        await page.locator('button.locale:visible').click()
        await page.waitForFunction(lang=>document.documentElement.lang===lang,lang)
        assert.equal(await ui.main.locator('.composer textarea').inputValue(),prompt)
      }
    }
    await button('Отправить').click()
    const id=await until(async()=>{
      const recent=(await state()).jobs.find(j=>j.kind==='generate'&&!queue.has(j.id))
      return recent?.id
    },'new answer')
    queue.add(id)
    const before=Date.now()
    await ui.go('queue')
    await ui.go('projects')
    timings.push(Date.now()-before)
    const finished=await done('generate',id)
    const chat=await api('chat',{id:finished.params.chat})
    assert.ok(chat.messages.some(m=>m.role==='user'&&m.content===prompt))
    assert.ok(chat.messages.some(m=>m.role==='assistant'))
    await until(async()=>!(await state()).hardware.cpu.processes.length,'inference worker release',12)
    const data=await measure(ui,cdp)
    measurements.push(data)
    if(n===2||n===6||n===11)console.log('After '+(n+1)+' replies',data)
  }
  const polls=[]
  const check=req=>{if(/^\/api\/(?:chat|job|history)$/.test(new URL(req.url()).pathname))polls.push(1)}
  page.on('request',check)
  await delay(1200)
  page.off('request',check)
  const last=await measure(ui,cdp,false), warm=measurements[2]
  const result={measurements,last,timings,elapsedMs:Date.now()-started,unexpectedPolls:polls.length}
  await writeFile(path.join(ui.base,'inference-lifetime.json'),JSON.stringify(result,null,2))
  assert.equal(polls.length,0)
  assert.equal((await state()).jobs.filter(j=>j.kind==='generate').length,12)
  assert.equal((await state()).chats.length,12)
  assert.equal(queue.size,12)
  assert.ok(last.documents<=warm.documents+1&&last.listeners<=warm.listeners+60)
  assert.ok(last.nodes<=warm.nodes+500&&last.heapMiB<warm.heapMiB+8)
  assert.ok(last.serviceMiB>0&&last.serviceMiB<warm.serviceMiB+20)
  assert.ok(timings.every(ms=>ms<10000))
  console.log('Idle',last,'longest queue and projects navigation',Math.max(...timings),'ms')
}

await session('text-stability',async ui=>{
  const {page,api,base,sample}=ui
  const config=sample.job.params.config
  assert.ok(config.width===32 && config.layers===2)
  const start=(n,steps)=>api('submit',{kind:'train',name:'Память '+n,params:{
    config,sources:[{id:sample.dataset}],tokenizer:sample.tokenizer,
    train:{device:'cpu',threads:1,steps,batch_size:2,eval_interval:Math.min(steps,32),
      eval_batches:1,save_interval:steps,sample_interval:steps,sample_tokens:4,prompts:[]}
  }})
  const cdp=await page.context().newCDPSession(page)
  try {
    await cdp.send('Performance.enable')
    if(process.argv.includes('--drafts'))return await draftLifetime(ui,cdp)
    if(process.argv.includes('--sessions'))return await inferenceLifetime(ui,cdp)
    if(process.argv.includes('--navigation'))return await navigation(ui,cdp)
    const attempts=await recover(ui)
    if(process.argv.includes('--errors'))return console.log('Retry after repair',attempts)
    console.log('Recovery',attempts.join(' → '))
    const report=await telemetry(ui,await start(1,256))
    const timings=await cycle(ui)
    const memory=[await measure(ui,cdp)]
    console.log('Warm',JSON.stringify(memory[0]))
    for(let i=0;i<10;i++) {
      const job=i<2?await start(i+2,12):null
      timings.push(...await cycle(ui))
      if(job) {
        const finished=await ui.done('train',job.id)
        assert.equal(finished.result.step,12)
        await until(async()=>!(await ui.state()).hardware.cpu.processes.length,'CPU worker release',12)
      }
      memory.push(await measure(ui,cdp))
      console.log('Loop '+(i+1),JSON.stringify(memory.at(-1)))
    }
    // Wait through a full 4.5-second hardware poll cycle on the home page.
    // Obsolete pages must have cancelled all timers, including training history polls.
    const stale=[]
    const observe=request=>{
      const endpoint=new URL(request.url()).pathname
      if(['/api/hardware','/api/history'].includes(endpoint))stale.push(endpoint)
    }
    page.on('request',observe)
    await delay(4800)
    page.off('request',observe)
    assert.deepEqual(stale,[],'Inactive pages continued to poll')
    memory.push(await measure(ui,cdp))
    console.log('Idle',JSON.stringify(memory.at(-1)))
    const first=memory[0],last=memory.at(-1)
    assert.ok(last.documents<=first.documents+1 && last.listeners<=first.listeners+60,'Retained listener or document growth')
    assert.ok(last.nodes<=first.nodes+500 && last.heapMiB<first.heapMiB+8,'Retained renderer heap growth')
    assert.ok(timings.every(n=>n<15000),'Unresponsive route')
    const sampleTimes=timings.toSorted((a,b)=>a-b)
    const routes={count:timings.length,median:sampleTimes[Math.floor(sampleTimes.length/2)],max:sampleTimes.at(-1)}
    console.log('Routes ms',JSON.stringify(routes))
    await writeFile(path.join(base,'stability.json'),JSON.stringify({attempts,report,memory,routes,stale},null,2))
  } finally {await cdp.detach()}
})
