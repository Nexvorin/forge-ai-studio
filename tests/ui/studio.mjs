import assert from 'node:assert/strict'
import { readFile,writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fresh, studio } from './desktop-harness.mjs'
import { visit } from './session.mjs'

const audit=process.argv.includes('--a11y')
const screenshots=process.argv.includes('--shots')
const large=process.argv.includes('--displays')
const base=await fresh(audit?'a11y-':large?'displays-':'routes-')
console.log('QA profile',path.basename(base))
const ui=await studio(base)
const {page,shot,marker,api,errors,close,settle}=ui
const failures=[], review=[], checks=[], wcag=[]
const standard=['home','projects','datasets','models','lessons','queue','settings','hardware','storage',
  'language','prepare','tokenizers','create','train','tune','chat','knowledge','search','test','experiments','evolution','distill','vision','imaging',
  'language/demo','prepare/guided','settings/resources','settings/models','settings/environment','vision/pets','imaging/demo','home']
const pages=large?['home','language','create','vision/pets','imaging/demo','lessons','settings','queue','home']:standard
const tests=large?
  [[1920,1080,1],[2560,1440,1.25],[2560,1440,1.5],[3840,2160,1],[3840,2160,1.75],[3840,2160,2]]:
  audit?[[1440,960,1],[640,560,2]]:screenshots?[[1672,940,1]]:[[1672,940,1],[1280,720,1],[960,660,1],[640,520,1],[640,520,2]]
let fs=0
async function viewport(w,h,zoom){
  await ui.size(w,h,zoom)
  // Native resize and zoom are independent messages, especially on 4K.
  await page.waitForFunction(([w,h,z])=>Math.abs(innerWidth-w/z)<2&&Math.abs(innerHeight-h/z)<2&&
    Math.abs(devicePixelRatio-z)<.025,[w,h,zoom],{timeout:3200}).catch(()=>{})
  const [ww,hh,scale]=await page.evaluate(()=>[innerWidth,innerHeight,devicePixelRatio])
  if(Math.abs(ww-w/zoom)>1||Math.abs(hh-h/zoom)>1||Math.abs(scale-zoom)>.025){
    throw Error('Window size mismatch, requested '+[w,h,zoom].join('x')+', got '+[ww,hh,scale].join('x'))
  }
  console.log('Viewport',ww,hh,scale)
}
async function inspect(key,lang,theme,tag){
  const dims=await page.evaluate(()=>{
    const main=document.querySelector('main'), bar=document.querySelector('.appbar')
    const all=[...document.querySelectorAll('h1,h2,h3,button,summary,legend,label,dt,dd,nav,header,small,option,.panel,.row,.tabbar,.split,main,.stack,.grid2,section')]
    const over=[], clipped=[]
    for(const el of all){
      if(el.offsetWidth<1||el.offsetHeight<1)continue
      const styles=getComputedStyle(el),b=el.getBoundingClientRect()
      const delta=el.scrollWidth-el.clientWidth
      if(delta<3&&b.left>=-2&&b.right<=innerWidth+2)continue
      if(el.closest('dialog:not([open])'))continue
      if(styles.overflowX==='auto'||styles.overflowX==='scroll')continue
      const name=(el.localName+'.'+[...el.classList].slice(0,3).join('.')).slice(0,70)
      if(delta>2&&styles.textOverflow!=='ellipsis'&&['hidden','clip'].includes(styles.overflowX))
        clipped.push([name,delta])
      if(b.left< -2||b.right>innerWidth+2||delta>=3)over.push([name,delta,Math.round(b.right-innerWidth)])
    }
    const cap=document.querySelector('.locale').getBoundingClientRect()
    const cyrillic= document.documentElement.lang==='en' ? (document.body.innerText.match(/[а-яёА-ЯЁ]{2,}/g)||[]).slice(0,12):[]
    return {
      width:innerWidth,height:innerHeight,zoom:devicePixelRatio,main:main.scrollWidth-main.clientWidth,
      header:bar.scrollWidth-bar.clientWidth,app:document.body.scrollWidth-innerWidth,
      controlsHidden:cap.left<0||cap.right>innerWidth+1||cap.width<10,
      clipping:clipped.slice(0,14),overflow:over.slice(0,12),heading:!!main.querySelector('h1')?.innerText.trim(),cyrillic,
      theme:document.documentElement.dataset.theme,language:document.documentElement.lang,
      controls:document.querySelectorAll('main button,main input,main select,main textarea').length,
    }
  })
  const record={key,lang,theme,tag,...dims}
  checks.push(record)
  if(Math.max(dims.main,dims.header,dims.app)>1 || dims.controlsHidden||!dims.heading||dims.language!==lang||dims.theme!==theme){
    failures.push(record)
    if(fs++<12)console.log('Layout',key,tag,lang,dims.main,dims.header,dims.app,dims.overflow.slice(0,2))
  }
  if(dims.clipping.length || dims.overflow.length || dims.cyrillic.length)review.push(record)
  if(audit){
    const found=await page.evaluate(async()=>{
      const results=await window.axe.run(document,{runOnly:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa'],resultTypes:['violations']})
      return results.violations.map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.slice(0,6).map(n=>({target:n.target,summary:n.failureSummary}))}))
    })
    for(const violation of found)wcag.push({key,lang,tag,...violation})
  }
  if(screenshots || large&&['home','language','vision/pets'].includes(key) || dims.main>1&&fs<12){
    await shot([key.replaceAll('/','-'),lang,theme,tag].join('-'))
  }
}
try{
  await page.emulateMedia({reducedMotion:'reduce'})
  if(audit){
    const code=await readFile(new URL('../../frontend/node_modules/axe-core/axe.min.js',import.meta.url),'utf8')
    await page.evaluate(code)
    assert.equal(await page.evaluate(()=>window.axe.version),'4.14.1')
  }
  for(const [lang,theme] of [['ru','dark'],['en','light']]){
    if(lang==='en'){
      await ui.size(1440,960)
      await ui.go('settings')
      await page.locator('.theme-option.light').click()
      await page.waitForFunction(()=>document.documentElement.dataset.theme==='light')
      await page.locator('.locale:visible').click()
      await page.waitForFunction(()=>document.documentElement.lang==='en')
    }
    for (const [w,h,zoom] of tests){
      const tag=w+'x'+h+'-'+zoom*100
      const count=checks.length
      await viewport(w,h,zoom)
      for(const key of pages){
        const [route,target='']=key.split('/')
        try{
          await visit(ui,route,target)
          await inspect(key,lang,theme,tag)
        }catch(e){console.error('Failed screen',key,lang,theme,tag);await shot('failed').catch(()=>{});throw e}
      }
      console.log(lang,theme,tag,checks.length-count,'screens, cumulative failures',failures.length,wcag.length)
    }
  }
  const state=await api('state')
  assert.equal(state.jobs.length,0)
}finally{
  await close()
  await writeFile(path.join(base,'review.json'),JSON.stringify({checks,review,failures,wcag,errors},null,2))
  console.log('Totals',checks.length,failures.length,review.length,wcag.length,errors)
}
assert.deepEqual(errors,[])
assert.equal(failures.length,0)
assert.equal(wcag.length,0)
