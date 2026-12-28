// Tests run against an isolated, authenticated desktop checkout. No saved user
// sessions, pre-populated libraries, external browser or command line tokens.
import assert from 'node:assert/strict'
import path from 'node:path'
import { studio, fresh, root } from './desktop-harness.mjs'
import { setTimeout as wait } from 'node:timers/promises'

const aliases = {
  'Обзор лаборатории':'home','Главная':'home','Мои модели':'models','Модели':'models',
  'Создание модели':'create','Проекты':'projects','Языковые модели':'language',
  'Чат':'chat','База знаний':'knowledge','Датасеты':'datasets','Поиск данных':'search',
  'Обработка данных':'prepare','Токенизаторы':'tokenizers','Обучение':'train','Дообучение':'tune',
  'Эксперименты':'experiments','Эволюция модели':'evolution','Тестирование':'test',
  'Очередь задач':'queue','Оборудование':'hardware','Хранилище':'storage','Настройки':'settings',
  'Дистилляция':'distill','Уроки':'lessons','Распознавание':'vision','Генерация изображений':'imaging',
}
const routes = new Set(Object.values(aliases))
export async function exampleRun({api,stamp},benchmark=false){
  const chain=await api('pipeline_new',{
    name:'Декодер '+stamp,paths:[path.join(root,'examples','routes-ru.jsonl')],
    train:{device:'cpu',threads:1,steps:12,batch_size:2,eval_interval:4,save_interval:4,eval_batches:1},
    seconds:30,benchmark,report:true,vocab_size:384,preset:'tiny',prep:{near_dedup:false,val_pct:10},
  })
  const end=Date.now()+65000
  do{
    const state=await api('state')
    assert.ok(!state.jobs.some(j=>j.status==='failed'),'Example run failed')
    const run=state.jobs.find(j=>j.kind==='train'&&j.status==='completed'&&j.name.startsWith(chain.name))
    if(run)return run
    await wait(250)
  }while(Date.now()<end)
  throw Error('Example did not finish in time')
}
export async function visit(ui,key,target=''){
  assert.ok(routes.has(key),key)
  const {page,settle}=ui
  const main=page.locator('main')
  const old=await main.locator('h1').first().elementHandle({timeout:2000}).catch(()=>null)
  const changed=await page.evaluate(({key,target})=>{
    if(history.state?.page===key&&(history.state?.target||'')===target)return false
    history.replaceState({page:key,target},'')
    window.dispatchEvent(new PopStateEvent('popstate'))
    return true
  },{key,target})
  if(changed&&old&&!(key==='home'&&await old.evaluate(el=>el.isConnected&&!!el.closest('.reforge-home'))))
    await page.waitForFunction(el=>!el.isConnected,old,{timeout:3500})
  await old?.dispose()
  await main.locator('h1').first().waitFor({timeout:7000})
  await main.locator('.loading:visible').first().waitFor({state:'hidden',timeout:8500})
  await settle()
}

export async function session(name, action) {
  const base=await fresh(name+'-')
  const output=path.join(base,'tmp')
  const ui=await studio(base)
  const {page,errors,api,close,marker}=ui
  const main=page.locator('main')
  const dialog=page.locator('dialog[open]')
  const button=(name,scope=main)=>scope.getByRole('button',{name,exact:true})
  const heading=name=>page.getByRole('heading',{name,level:1,exact:true})
  const open=async title=>{
    const route=aliases[title]
    assert.ok(route,'Unknown page '+title)
    if(await marker('nav-'+route).isVisible())await ui.go(route)
    else if(await marker('tool-'+route).isVisible())await marker('tool-'+route).click()
    else await visit(ui,route)
    await main.locator('h1').first().waitFor()
    await ui.settle()
  }
  const input=(name,scope=main)=>scope.getByLabel(name).first()
  const stamp=String(Date.now()).slice(-7)
  const shot=async label=>{
    await ui.shot(label+'-flow')
    const overflow=await main.evaluate(el=>el.scrollWidth-el.clientWidth)
    if(overflow>1)errors.push(label+' horizontal overflow '+overflow)
  }
  try{
    await ui.size(1440,960)
    await page.emulateMedia({reducedMotion:'reduce'})
    await action({...ui,main,button,heading,input,open,dialog,shot,stamp,output,api})
    assert.deepEqual(errors,[])
    console.log('Passed',name,path.basename(base))
  }catch(error){
    await ui.shot('failed-'+name).catch(()=>{})
    console.error(name,path.basename(base),errors)
    throw error
  }finally{await close()}
}
