// Launch only a disposable Studio installation / checkout with a fresh Chromium session.
// Never connect to a personal browser or use an existing Studio service.
import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { mkdir, mkdtemp, writeFile, stat, realpath } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { _electron } from '../../frontend/node_modules/playwright-core/index.mjs'

export const root = fileURLToPath(new URL('../..',import.meta.url))
export const build = path.join(root,'build','reforge')
const qa = path.join(build,'qa')
const resolve = (...args) => path.join(...args)

export async function fresh(prefix='studio-',lang='ru'){
  assert.match(prefix,/^[\w-]{1,48}$/)
  assert.ok(['ru','en'].includes(lang))
  await mkdir(qa,{recursive:true})
  const base = await mkdtemp(path.join(qa,prefix))
  for(const name of ['window','local','roaming','profile','tmp','cache','service','data','library','shots'])
    await mkdir(path.join(base,name))
  await writeFile(path.join(base,'window','language'),lang)
  return base
}

export async function studio(base,{fixture,exe,scale=1,gpu=false,checkBoot=false,onBoot,afterClose=600}={}){
  assert.ok((await realpath(base)).startsWith(qa+path.sep))
  const env = {
    FORGE_HOME:resolve(base,'library'),FORGE_SESSION_DIR:resolve(base,'service'),
    FORGE_AI_ROOT:resolve(base,'data'),FORGE_CACHE:resolve(base,'cache'),
    FORGE_RUNTIME:resolve(build,'venv'),FORGE_SOFTWARE_UI:'1',
    LOCALAPPDATA:resolve(base,'local'),APPDATA:resolve(base,'roaming'),USERPROFILE:resolve(base,'profile'),
    TEMP:resolve(base,'tmp'),TMP:resolve(base,'tmp'),HF_HOME:resolve(base,'cache','hf'),
    HF_HUB_OFFLINE:'1',HF_HUB_DISABLE_TELEMETRY:'1',TRANSFORMERS_OFFLINE:'1',
    PYTHONNOUSERSITE:'1',PYTHONDONTWRITEBYTECODE:'1',OMP_NUM_THREADS:'2',MKL_NUM_THREADS:'2',
    ...(!gpu && { CUDA_VISIBLE_DEVICES:'-1' }),
  }
  if(fixture)env.FORGE_TEST_UI=fixture
  for(const key of ['SystemRoot','WINDIR','SystemDrive','PATH','PATHEXT','ComSpec','ProgramFiles',
    'ProgramW6432','ProgramData','NUMBER_OF_PROCESSORS','PROCESSOR_IDENTIFIER','PROCESSOR_ARCHITECTURE']) {
    if(process.env[key])env[key]=process.env[key]
  }
  const executablePath=exe||resolve(build,'packaging','electron','electron.exe')
  const args=[...(!exe?[path.join(root,'desktop')]:[]),'--disable-background-networking',
    '--disable-component-update','--disable-gpu','--force-device-scale-factor='+scale]
  const start=Date.now()
  const app=await _electron.launch({executablePath,cwd:root,args,env,timeout:45000})
  const errors=[]
  let page
  async function close(){
    if(!app.process().exitCode && !app.process().killed){
      const ended=new Promise(resolve=>app.process().once('exit',resolve))
      await app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows()[0]?.close()).catch(()=>{})
      const clean=await Promise.race([ended.then(()=>true),delay(5000, false,{ref:false})])
      if(!clean) {
        errors.push('Window did not close normally')
        await app.close().catch(()=>{})
      }
    }
    if(afterClose)await delay(afterClose)
  }
  try{
    app.context().on('request',req=>{
      const url=new URL(req.url())
      if(['http:','https:','ws:','wss:'].includes(url.protocol)&&url.hostname!=='127.0.0.1')errors.push('External request')
    })
    if(onBoot)await onBoot(app,Date.now()-start)
    page=await app.firstWindow({timeout:20000})
    const primary=()=>app.windows().find(candidate=>!candidate.isClosed() && candidate.url().startsWith('http://127.0.0.1:'))
    for(let i=0;i<200 && !primary();i++)await delay(60)
    page=primary()||page
    page.setDefaultTimeout(15000)
    page.on('pageerror',err=>errors.push('pageerror '+err.name+' '+err.message.replace(/([a-z]:[\\/]|Bearer |\btoken\b).*/i,'[masked]').slice(0,170)))
    page.on('response',res=>{
      const url=new URL(res.url())
      if(res.status()>=400 && url.hostname==='127.0.0.1')errors.push(res.status()+' '+url.pathname)
    })
    const marker=key=>page.locator('[data-learn="'+key+'"]:visible').first()
    const gui=await app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows().length===1)
    assert.equal(gui,true)
    if(checkBoot){
      await delay(10)
      const png=await app.evaluate(async({BrowserWindow})=>{
        const contents=BrowserWindow.getAllWindows()[0]?.contentView.children[0]?.webContents
        if(!contents || contents.getURL()!=='forge-boot://studio/index.html')return null
        return (await contents.capturePage()).toPNG().toString('base64')
      })
      console.log('Startup layer present',!!png,Date.now()-start)
      if(png)await writeFile(resolve(base,'shots','startup.png'),Buffer.from(png,'base64'))
    }
    await marker('topic-vision').waitFor({timeout:35000})
    const firstRender=Date.now()-start
    const hasView=()=>app.evaluate(({BrowserWindow})=>!!BrowserWindow.getAllWindows()[0]?.contentView.children.length)
    const waitForUI=async()=>{
      for(let i=0;i<80;i++){
        if(!await hasView())return
        await delay(80)
      }
      throw Error('Splash retained above the window')
    }
    await waitForUI()
    const ready=Date.now()-start
    assert.equal(await page.evaluate(()=>location.hash==='' && sessionStorage.getItem('forge-token')===null && typeof window.require==='undefined' && typeof window.forge.pick==='function'),true)
    assert.equal(await stat(resolve(base,'service','current.json')).catch(()=>null),null)
    const settle=async()=>{
      await page.evaluate(async()=>{
        await document.fonts.ready
        await Promise.all([...document.images].filter(el=>el.offsetWidth).map(el=>el.decode().catch(()=>{})))
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
      })
    }
    const size=async(width,height,zoom=1)=>{
      await app.evaluate(({BrowserWindow},{width,height,zoom})=>{
        const w=BrowserWindow.getAllWindows()[0]
        if(w.isMaximized())w.unmaximize()
        w.setContentSize(width,height)
        w.webContents.setZoomFactor(zoom)
      },{width,height,zoom})
      await settle()
      return page.evaluate(()=>[innerWidth,innerHeight,devicePixelRatio])
    }
    const shot=async label=>{
      assert.match(label,/^[a-zA-Z0-9._-]+$/)
      await settle()
      // capturePage follows native zoom. A Playwright screenshot can crop the
      // right and lower halves of a zoomed Electron window.
      if(await page.evaluate(()=>devicePixelRatio!==1)){
        const png=await app.evaluate(async({BrowserWindow})=>{
          const win=BrowserWindow.getAllWindows()[0]
          return (await win.webContents.capturePage()).toPNG().toString('base64')
        })
        await writeFile(resolve(base,'shots',label+'.png'),Buffer.from(png,'base64'))
      }else await page.screenshot({path:resolve(base,'shots',label+'.png'),animations:'disabled'})
    }
    const api=(action,body={})=>page.evaluate(async({action,body})=>{
      const res=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-Forge-Language':document.documentElement.lang},body:JSON.stringify(body)})
      if(!res.ok)throw Error('Studio '+action+' HTTP '+res.status)
      return res.json()
    },{action,body})
    const go=async(key)=>{
      const button=marker('nav-'+key)
      if(!await button.isVisible())await page.locator('.mobile-menu:visible').click()
      await button.click()
      await page.waitForFunction(key=>history.state?.page===key,key)
      await settle()
    }
    const splash=async(label,ms=2770)=>{
      const start=Date.now()
      await page.evaluate(()=>window.forge.replay())
      await delay(ms)
      const png=await app.evaluate(async({BrowserWindow})=>{
        const contents=BrowserWindow.getAllWindows()[0]?.contentView.children[0]?.webContents
        if(!contents)return null
        return (await contents.capturePage()).toPNG().toString('base64')
      })
      assert.ok(png,'Startup animation finished too early')
      await writeFile(resolve(base,'shots',label+'.png'),Buffer.from(png,'base64'))
      await waitForUI()
      return Date.now()-start
    }
    return {base,app,page,marker,errors,shot,go,settle,api,size,close,start,ready,firstRender,hasView,waitForUI,splash}
  }catch(e){
    if(page)await page.screenshot({path:resolve(base,'shots','failed-start.png')}).catch(()=>{})
    console.error('Launch issues',errors)
    await close()
    throw e
  }
}
