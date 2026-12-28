// Private Electron profile, synthetic input and the software renderer. Sample the live
// DOM transforms in rAF without screenshots, forced layout or a profiler in production.
import assert from 'node:assert/strict'
import { basename } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fresh, studio } from './desktop-harness.mjs'

const base=await fresh('motion-')
const ui=await studio(base)
try {
  await ui.size(1672,940)
  const t=Date.now()
  await ui.page.evaluate(()=>window.forge.replay())
  const id=await ui.app.evaluate(async ({BrowserWindow})=>{
    const view=BrowserWindow.getAllWindows()[0]?.contentView.children[0]?.webContents
    if(view?.getURL()!=='forge-boot://studio/index.html')return null
    await view.executeJavaScript(`(()=>{
      const logo=document.querySelector('img')
      window.motionSamples=[]
      const sample=now=>{
        const m=new DOMMatrix(logo.style.transform)
        window.motionSamples.push([now,Number(logo.style.opacity),m.e,m.a])
        requestAnimationFrame(sample)
      }
      requestAnimationFrame(sample)
    })()`)
    return view.id
  })
  assert.ok(id)
  const samples=[]
  let frames=[]
  for(const ms of [330,830,1330,1830,2330,2830,3150,3360,3430]){
    await delay(Math.max(0,ms-Date.now()+t))
    const sample=await ui.app.evaluate(async({webContents,app},id)=>{
      const view=webContents.fromId(id)
      if(!view||view.isDestroyed())return null
      const usage=app.getAppMetrics().find(x=>x.pid===view.getOSProcessId())
      return {cpu:usage?.cpu.percentCPUUsage,frames:await view.executeJavaScript('window.motionSamples')}
    },id).catch(()=>null)
    if(!sample)break
    frames=sample.frames
    if(sample.cpu!=null)samples.push(Number(sample.cpu.toFixed(2)))
  }
  await ui.waitForUI()
  const elapsed=Date.now()-t
  assert.ok(frames.length>45)
  const active=frames.filter(([ms])=>ms>450)
  const gaps=active.slice(1).map(([time],i)=>time-active[i][0]).sort((a,b)=>a-b)
  const flight=frames.filter(([,a])=>a===1)
  const dx=flight.slice(1).map(([, ,x],i)=>flight[i][2]-x)
  const span=flight[0][2]-flight.at(-1)[2]
  const jump=Math.max(...dx)/span
  console.log(basename(base),{renderMs:ui.firstRender,readyMs:ui.ready,replayMs:elapsed,frames:frames.length,
    medianMs:+gaps[Math.floor(gaps.length/2)].toFixed(1),p95Ms:+gaps[Math.floor(gaps.length*.95)].toFixed(1),
    maxMs:+gaps.at(-1).toFixed(1),shiftPx:Math.round(span),largestStepPct:+(100*jump).toFixed(1),cpuPct:samples})
  assert.ok(elapsed>=3400&&elapsed<5000)
  assert.ok(flight.length>10&&flight.at(-1)[3]<.33&&span>180)
  assert.ok(dx.every(shift=>shift>=-.1)&&jump<.55)
  assert.equal(await ui.hasView(),false)
  assert.equal(await ui.app.evaluate(({webContents},id)=>!!webContents.fromId(id),id),false)
  assert.deepEqual(ui.errors,[])
} finally {
  await ui.close()
}
