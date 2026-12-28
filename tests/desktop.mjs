// Use a clean, per-run Studio profile and the development Electron binary only.
import assert from 'node:assert/strict'
import {readFile, writeFile} from 'node:fs/promises'
import path from 'node:path'
import {setTimeout as delay} from 'node:timers/promises'
import { fresh, studio } from './ui/desktop-harness.mjs'

const base=await fresh('desktop-')
console.log('Desktop test',path.basename(base))
const file=name=>path.join(base,'shots',name+'.png')
const perf=[]
const bootFrames=[]
const inspectBoot=async app=>app.evaluate(async({BrowserWindow})=>{
  const wc=BrowserWindow.getAllWindows()[0]?.contentView.children[0]?.webContents
  if(!wc||wc.getURL()!=='forge-boot://studio/index.html')return null
  return wc.executeJavaScript(`(()=>{
    const logo=document.querySelector('img'), title=document.querySelector('h1'), p=document.querySelector('progress')
    if(!logo||!title||!p)return null
    const box=logo.getBoundingClientRect()
    return {locale:document.documentElement.lang,step:p.value,progress:p.max,
      title:+getComputedStyle(title).opacity,logo:+getComputedStyle(logo).opacity,
      x:Math.round(box.left),height:Math.round(box.height),minimal:document.body.classList.contains('minimal'),
      sandbox:typeof require==='undefined'&&typeof process==='undefined'&&!window.forge,
      time:Math.round(performance.now())}
  })()`)
}).catch(()=>null)
const frame=async (app,label)=>{
  const data=await app.evaluate(async({BrowserWindow})=>{
    const wc=BrowserWindow.getAllWindows()[0]?.contentView.children[0]?.webContents
    if(!wc||wc.getURL()!=='forge-boot://studio/index.html')return null
    return (await wc.capturePage()).toPNG().toString('base64')
  })
  if(data)await writeFile(file(label),Buffer.from(data,'base64'))
  return !!data
}
async function clip(ui){
  const before=Date.now()
  await ui.page.evaluate(()=>window.forge.replay())
  const start=Date.now()
  for (const [ms,name] of [[250,'glow'],[980,'waves'],[1920,'assembly'],[2520,'title'],[2870,'logo'],[3260,'flight']]){
    await delay(Math.max(0,ms-Date.now()+start))
    const row=await inspectBoot(ui.app)
    assert.ok(row,'Missing replay frame '+name)
    assert.ok(row.sandbox&&row.step===4&&row.progress===4)
    assert.ok(await frame(ui.app,name))
    bootFrames.push({...row,name})
  }
  await ui.waitForUI()
  const total=Date.now()-before
  assert.ok(total>3250 && total<5500,'Replay timing '+total)
  const [early,wave,building,,full,flight]=bootFrames
  assert.equal(early.logo,0)
  assert.equal(wave.logo,0)
  assert.ok(building.logo>0 && building.logo<1)
  assert.equal(full.logo,1)
  assert.ok(full.title>.95 && flight.x<full.x && flight.height<full.height && flight.title<full.title)
  console.log('Replay',total,bootFrames.map(f=>[f.name,f.time,f.logo,f.title,f.x,f.height]))
}
const waitAppearance=async expected=>{
  for(let n=0;n<45;n++){
    const current=await readFile(path.join(base,'window','appearance.json'),'utf8').then(JSON.parse).catch(()=>null)
    if(current&&Object.entries(expected).every(([k,v])=>v===current[k]))return
    await delay(65)
  }
  assert.fail('Appearance did not persist')
}
async function startup(onBoot,action){
  let seen=false
  const ui=await studio(base,{afterClose:0,onBoot:async app=>{
    for(let i=0;i<20;i++){
      const state=await inspectBoot(app)
      if(state){
        console.log('Initial layer',state.time,state.step,state.minimal)
        assert.ok(state.sandbox&&state.step<=4)
        seen=true
        await onBoot(state,app)
        return
      }
      await delay(24)
    }
  }})
  perf.push({start:ui.firstRender,ready:ui.ready,splash:seen})
  try{
    await ui.size(1672,940)
    await action(ui,seen)
  } catch(e){
    await ui.shot('desktop-failed').catch(()=>{})
    throw e
  } finally{
    await ui.close()
    console.log('Startup',perf.at(-1),'errors',ui.errors)
  }
  assert.deepEqual(ui.errors,[])
}
await startup(async(initial,app)=>{
  assert.ok(initial.step<4)
  assert.equal(initial.locale,'ru')
  await frame(app,'starting')
},async(ui,seen)=>{
  assert.ok(seen)
  const {app,page,marker,shot,api}=ui
  const state=await api('state')
  assert.equal(state.version,'0.3.0')
  assert.ok(state.interface.intro)
  assert.deepEqual(await app.evaluate(({BrowserWindow})=>{
    const list=BrowserWindow.getAllWindows()
    const prefs=list[0].webContents.getLastWebPreferences()
    return [list.length,prefs.sandbox,prefs.contextIsolation,prefs.nodeIntegration,prefs.webSecurity]
  }),[1,true,true,false,true])
  assert.deepEqual(await page.evaluate(async()=>{
    const f=window.forge
    const denied=await Promise.all([f.appearance({splash:1,theme:'dark'}),f.pick('unsupported'),f.setLanguage('xx'),
      f.saveText('bad.exe',''),f.reveal('relative')].map(p=>p.then(()=>false,()=>true)))
    return [!location.hash,typeof window.require,typeof window.process,denied.every(Boolean)]
  }),[true,'undefined','undefined',true])
  await shot('home')
  await clip(ui)
  const before=Date.now()
  await page.evaluate(()=>window.forge.replay())
  await delay(160)
  await app.evaluate(({BrowserWindow})=>{
    const wc=BrowserWindow.getAllWindows()[0].contentView.children[0].webContents
    wc.sendInputEvent({type:'keyDown',keyCode:'Escape'})
    wc.sendInputEvent({type:'keyUp',keyCode:'Escape'})
  })
  await ui.waitForUI()
  assert.ok(Date.now()-before<1800,'Escape did not skip replay')
  await page.getByText('Пропустить',{exact:true}).click()
  await page.getByText('Здесь появятся ваши проекты',{exact:true}).waitFor()
  await app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows()[0].focus())
  await marker('topic-language').hover()
  await marker('topic-language').focus()
  await page.waitForFunction(()=>document.querySelector('.typed span').offsetWidth>30)
  await shot('typing')
  await page.keyboard.press('Tab')
  assert.ok(await marker('topic-vision').evaluate(e=>e===document.activeElement))
  await page.waitForFunction(()=>Number(getComputedStyle(document.querySelector('.scan')).opacity)>.98)
  await shot('recognition')
  await page.keyboard.press('Tab')
  assert.ok(await marker('topic-imaging').evaluate(e=>e===document.activeElement))
  await page.waitForFunction(()=>Number(getComputedStyle(document.querySelector('.landscape canvas')).opacity)>.35)
  await page.waitForFunction(()=>Number(getComputedStyle(document.querySelector('.landscape canvas')).opacity)<.03)
  await shot('landscape')
  await page.keyboard.press('Control+b')
  await page.locator('.compact-nav').waitFor()
  await page.keyboard.press('Control+b')
  await page.locator('.compact-nav').waitFor({state:'hidden'})
  await page.keyboard.press('F1')
  const dialog=page.locator('dialog[open]')
  await dialog.waitFor()
  await page.keyboard.press('Escape')
  await dialog.waitFor({state:'hidden'})
  await page.keyboard.press('Control+k')
  await dialog.locator('input').fill('Настройки')
  await page.keyboard.press('Enter')
  await page.locator('.theme-option.light').click()
  await page.waitForFunction(()=>document.documentElement.dataset.theme==='light')
  await page.getByText('Уменьшить движение',{exact:true}).click()
  await waitAppearance({theme:'light',reduced:true,splash:true})
  const start=Date.now()
  await page.getByText('Посмотреть заставку',{exact:true}).click()
  for(let n=0;n<20&&!await ui.hasView();n++)await delay(20)
  await delay(220)
  assert.equal((await inspectBoot(app))?.minimal,true)
  await frame(app,'minimal')
  await ui.waitForUI()
  assert.ok(Date.now()-start<3000)
  await page.getByText('Показывать заставку при запуске',{exact:true}).click()
  await waitAppearance({splash:false,reduced:true})
  await page.locator('.locale:visible').click()
  await page.waitForFunction(()=>document.documentElement.lang==='en')
})
await startup(async()=>assert.fail('The splash is disabled'),async(ui,seen)=>{
  assert.equal(seen,false)
  const state=await ui.api('state')
  assert.deepEqual([state.interface.splash,state.interface.intro,state.interface.reduced,state.interface.theme],[false,false,true,'light'])
  assert.equal(await ui.page.evaluate(()=>document.documentElement.lang),'en')
  await ui.shot('home-light')
  await ui.page.keyboard.press('Control+j')
  await ui.page.waitForFunction(()=>history.state?.page==='queue')
  await ui.page.keyboard.press('Control+,')
  await ui.page.locator('.theme-option').first().waitFor()
  await ui.page.locator('label.toggle').nth(1).click()
  await waitAppearance({splash:true,reduced:true})
})
await startup(async(initial,app)=>{
  assert.equal(initial.locale,'en')
  let state=initial
  for(let n=0;n<10&&!state?.minimal;n++){
    await delay(22)
    state=await inspectBoot(app)
  }
  assert.equal(state?.minimal,true)
},async(ui,seen)=>{
  assert.ok(seen)
  assert.equal(await ui.page.evaluate(()=>document.documentElement.dataset.motion),'reduce')
  await ui.go('settings')
  await ui.page.locator('label.toggle').nth(2).click()
  await waitAppearance({splash:true,reduced:false})
})
await startup(async(initial,app)=>{
  assert.equal(initial.locale,'en')
  // During initialization this hides motion only. It must not bypass readiness.
  await app.evaluate(({BrowserWindow})=>{
    const wc=BrowserWindow.getAllWindows()[0].contentView.children[0].webContents
    wc.sendInputEvent({type:'keyDown',keyCode:'Escape'})
  })
},async(ui,seen)=>{
  assert.ok(seen)
  assert.equal((await ui.api('state')).version,'0.3.0')
  assert.equal(await ui.hasView(),false)
})
await writeFile(path.join(base,'results.json'),JSON.stringify({perf,bootFrames},null,2))
console.log('Independent sessions passed',perf.length)
