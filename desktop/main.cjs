const { app, BrowserWindow, WebContentsView, dialog, ipcMain, Menu, nativeTheme, protocol, session, shell } = require('electron')
const { spawn } = require('node:child_process')
const { randomUUID } = require('node:crypto')
const fs = require('node:fs')
const fsp = require('node:fs/promises')
const path = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')

// Splash resources have a private origin and a closed asset list. No file:// access.
protocol.registerSchemesAsPrivileged([{scheme:'forge-boot',privileges:{standard:true,secure:true}}])
const bootOrigin='forge-boot://studio/'
function privateBootProtocol() {
  const bundle={'index.html':'text/html; charset=utf-8','splash.js':'application/javascript; charset=utf-8',
    'style.css':'text/css; charset=utf-8','forge.svg':'image/svg+xml'}
  const ses=session.fromPartition('forge-boot')
  ses.protocol.handle('forge-boot',async request=>{
    const file=request.url.slice(bootOrigin.length)
    if(request.method!=='GET'||!request.url.startsWith(bootOrigin)||!Object.hasOwn(bundle,file))
      return new Response(null,{status:404})
    const data=await fsp.readFile(path.join(__dirname,'boot',file))
    return new Response(data,{headers:{
      'Content-Type':bundle[file],'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
      'Content-Security-Policy':"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; connect-src 'none'; form-action 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
      'Permissions-Policy':'camera=(), microphone=(), geolocation=(), display-capture=()',
    }})
  })
  ses.setPermissionRequestHandler((_w,_p,cb)=>cb(false))
  ses.setPermissionCheckHandler(()=>false)
  ses.on('will-download',event=>event.preventDefault())
}

const profile = path.join(process.env.LOCALAPPDATA, 'ForgeAIStudio')
const ai = process.env.FORGE_AI_ROOT || path.join(profile, 'Data')
const cache = process.env.FORGE_CACHE || path.join(ai, 'Cache', 'ForgeStudio')
const sessionDir = process.env.FORGE_SESSION_DIR || path.join(profile, 'service')
const root = app.isPackaged ? path.join(process.resourcesPath, 'studio') : path.dirname(__dirname)
const sourcePython = path.join(process.env.FORGE_RUNTIME || path.join(ai, 'Runtimes', 'ForgeStudio'), 'Scripts', 'python.exe')
const user = path.join(sessionDir, '..', 'window')
fs.mkdirSync(user, { recursive: true })
app.setPath('userData', user)
app.setPath('sessionData', path.join(cache, 'chromium', process.env.FORGE_SESSION_DIR ? 'testing' : 'studio'))
app.setAppUserModelId('local.forge.ai.studio')
const langFile = path.join(user, 'language')
let language
try { language = fs.readFileSync(langFile, 'utf8') } catch {}
function tr(ru, en) { return language === 'ru' ? ru : en }
if (process.env.FORGE_SOFTWARE_UI === '1') app.disableHardwareAcceleration()
let window, service

let child, cudaWarning = false
function runtimeEnvironment(temp, python) {
  // Start with an allowlist. Do not copy credentials, proxy options or Python hooks.
  const env = {}
  for(const key of ['SystemRoot','WINDIR','SystemDrive','LOCALAPPDATA','APPDATA','USERPROFILE',
    'ProgramFiles','ProgramFiles(x86)','ProgramData','CommonProgramFiles','NUMBER_OF_PROCESSORS',
    'PROCESSOR_ARCHITECTURE','PROCESSOR_IDENTIFIER','CUDA_VISIBLE_DEVICES','FORGE_HOME']) {
    if (process.env[key]!==undefined) env[key]=process.env[key]
  }
  if(!app.isPackaged && process.env.FORGE_TEST_UI){
    const fixture=fs.realpathSync(process.env.FORGE_TEST_UI)
    const projectBuild=path.join(root,'build','reforge') + path.sep
    if(!fixture.startsWith(projectBuild)||path.basename(fixture)!=='dist')throw Error('Invalid test build')
    env.FORGE_TEST_UI=fixture
  }
  env.PATH=[path.dirname(python),path.join(process.env.SystemRoot,'System32'),process.env.SystemRoot].join(path.delimiter)
  return {...env,FORGE_SESSION_DIR:sessionDir,FORGE_AI_ROOT:ai,FORGE_CACHE:cache,
    TEMP:temp,TMP:temp,PYTHONUTF8:'1',PYTHONNOUSERSITE:'1',PYTHONDONTWRITEBYTECODE:'1',
    HF_HOME:path.join(cache,'huggingface'),HF_HUB_DISABLE_TELEMETRY:'1',HF_HUB_OFFLINE:'1',
    TRANSFORMERS_OFFLINE:'1',TOKENIZERS_PARALLELISM:'false',OMP_NUM_THREADS:'1',TORCH_FORCE_WEIGHTS_ONLY_LOAD:'1'}
}
const failedService = ()=>new Error(tr('Управляющий сервис не запустился. Проверьте доступ к хранилищу и восстановите окружение.', 'The local service could not start. Check library access and repair the installation.'))
async function connect() {
  if (!app.isPackaged) return connectWith(sourcePython)
  let runtime
  try {
    const { chooseRuntime } = require('./runtime.cjs')
    runtime = await chooseRuntime(process.resourcesPath, require('./runtime-pins.json'), user)
  } catch {
    throw new Error(tr('Не найдено проверенное окружение студии. Переустановите приложение в новую папку.',
      'Missing runtime or integrity check failed. Reinstall the studio in a new folder.'))
  }
  if (closing || !window) return
  cudaWarning = runtime.warning
  try {
    return await connectWith(runtime.python)
  } catch (error) {
    // Retry once, only after the optional worker actually exited. The next
    // worker has its own new pipes and cannot inherit an active session.
    if (!runtime.cuda || closing || !window || !child || child.exitCode === null || child.exitCode === 0)
      throw error
    if (!child.stdin.destroyed) child.stdin.end()
    child.stdout.destroy()
    child = undefined
    cudaWarning = true
    return connectWith(runtime.cpu)
  }
}
async function connectWith(python) {
  if (!fs.existsSync(python) || !fs.existsSync(path.join(root, 'forge', app.isPackaged ? 'server.pyc' : 'server.py')))
    throw new Error(tr('Не найдено окружение студии. Проверьте установку.', 'Missing runtime. Check the installation and Python path.'))
  const temp=path.join(cache,'Temp')
  fs.mkdirSync(temp,{recursive:true})
  const processHandle=child=spawn(python,['-X','utf8','-B','-s','-m','forge.server','--desktop'],{
    cwd:root,env:runtimeEnvironment(temp,python),windowsHide:true,stdio:['pipe','pipe','ignore'],shell:false,
  })
  // A single, bounded handshake over the child's private pipe. Closing stdin
  // relinquishes ownership even if Chromium or the desktop main process crashes.
  processHandle.stdin.on('error',()=>{})
  const info=await new Promise((resolve,reject)=>{
    let buf=''
    const fail=()=>{clearTimeout(timer);reject(failedService())}
    const timer=setTimeout(fail,40000)
    processHandle.once('error',fail)
    processHandle.once('exit',fail)
    processHandle.stdout.setEncoding('utf8')
    const receive=chunk=>{
      buf+=chunk
      if(buf.length>1024)return fail()
      if(!buf.includes('\n'))return
      try{
        const data=JSON.parse(buf)
        if(!Number.isInteger(data.port)||data.port<1024||data.port>65535||
           !/^[0-9a-f]{32}$/.test(data.nonce)||!/^[A-Za-z0-9_-]{54}$/.test(data.token))return fail()
        processHandle.stdout.off('data',receive)
        clearTimeout(timer)
        processHandle.off('exit',fail)
        buf=''
        resolve(data)
      }catch{fail()}
    }
    processHandle.stdout.on('data',receive)
  })
  const origin='http://127.0.0.1:'+info.port
  for(let i=0;i<60 && processHandle.exitCode===null;i++){
    try {
      const result=await fetch(origin+'/health',{signal:AbortSignal.timeout(800),redirect:'error'})
      const status=await result.json()
      if(result.ok && status.app==='forge-studio' && status.nonce===info.nonce &&
          status.version===app.getVersion())return {origin,token:info.token}
    } catch { /* The socket is bound before the server accepts connections. */ }
    await delay(80)
  }
  throw failedService()
}
function releaseService() {
  service=undefined
  if(child && !child.stdin.destroyed) child.stdin.end()
}

function handle(channel, fn) {
  ipcMain.handle(channel, (event, ...args) => {
    if (!window || !service || event.senderFrame !== window.webContents.mainFrame ||
        event.senderFrame.origin !== service.origin) throw new Error(tr('Действие недоступно.', 'Action unavailable.'))
    return fn(...args)
  })
}

handle('studio:language', async value => {
  if (value !== 'ru' && value !== 'en') throw new Error('Invalid language')
  const tmp = langFile + randomUUID()
  await fsp.writeFile(tmp, value, { flag: 'wx' })
  await fsp.rename(tmp, langFile)
  language = value
})

handle('files:pick', async kind => {
  const properties = { file: ['openFile'], files: ['openFile', 'multiSelections'], folder: ['openDirectory'] }
  if (typeof kind !== 'string' || !Object.hasOwn(properties, kind)) throw new Error(tr('Неизвестный вид выбора.', 'Unknown selection type.'))
  const { canceled, filePaths } = await dialog.showOpenDialog(window, {
    properties: properties[kind], buttonLabel: tr('Выбрать','Select'), title: kind === 'folder' ? tr('Выбрать папку','Select folder') : tr('Выбрать файлы','Select files')
  })
  return canceled ? [] : filePaths
})
async function desktopPath(input,mode) {
  if (!service || typeof input !== 'string' || input.length>32760 || !/^[a-z]:[\\/]/i.test(input) || /[:\0]/.test(input.slice(2)))
    throw new Error(tr('Нужен путь на локальном диске.', 'Choose a local path.'))
  const res = await fetch(service.origin+'/api/desktop_path',{
    method:'POST',redirect:'error',signal:AbortSignal.timeout(4500),
    headers:{'Content-Type':'application/json','X-Forge-Token':service.token},
    body:JSON.stringify({path:input,mode})
  })
  const target=res.ok ? (await res.json()).path : null
  if (typeof target!=='string' || path.normalize(input)!==target)
    throw new Error(tr('Проверьте локальный путь. Ссылки и сетевые диски недоступны.', 'Check the local path. Links and network drives are unavailable.'))
  return target
}
handle('files:reveal', async input => {
  const file = await desktopPath(input,'reveal')
  shell.showItemInFolder(file)
})
handle('files:save', async (name, text) => {
  const permitted = /\.(txt|md|json|jsonl|csv)$/i
  if (typeof name !== 'string' || name.length>200 || path.basename(name) !== name || /[<>:"|?*\x00-\x1f]/.test(name) ||
      /^(?:con|nul|prn|aux|com[0-9]|lpt[0-9])\./i.test(name) || !permitted.test(name) ||
      typeof text !== 'string' || Buffer.byteLength(text) > 16 * 1024 * 1024)
    throw new Error(tr('Выберите текстовый формат до 16 МиБ.', 'Choose a text file up to 16 MiB.'))
  const { filePath, canceled } = await dialog.showSaveDialog(window, {
    defaultPath: name, title: tr('Сохранить текст','Save text'), buttonLabel: tr('Сохранить','Save'),
    filters: [{ name: tr('Текст','Text'), extensions: [path.extname(name).slice(1)] }]
  })
  if (canceled || !filePath) return null
  if (!permitted.test(filePath) || !/^[a-z]:[\\/]/i.test(filePath) || filePath.slice(2).includes(':'))
    throw new Error(tr('Укажите текстовый файл на локальном диске.', 'Choose a local text file.'))
  await desktopPath(filePath,'save')
  const parent = path.dirname(filePath)
  if ((await fsp.realpath(parent)).toLowerCase() !== parent.toLowerCase() || /[. ]$/.test(parent))
    throw new Error(tr('Выберите локальную папку без ссылок.', 'Choose a local folder without links.'))
  const temp = filePath + '.' + randomUUID() + '.tmp'
  await fsp.writeFile(temp, text, { encoding: 'utf8', flag: 'wx' })
  try { await desktopPath(filePath,'save'); await fsp.rename(temp, filePath) }
  catch (err) { await fsp.unlink(temp).catch(() => {}); throw err }
  return filePath
})

let overlay, bootState, splashFlags, startupTimer, closing = false, cameraUntil = 0
const uiFile = path.join(user, 'appearance.json')
function readAppearance() {
  try {
    const data = JSON.parse(fs.readFileSync(uiFile, 'utf8'))
    if (validAppearance(data)) return data
  } catch { /* Defaults are used on first launch. */ }
  return { theme:'dark', splash:true, reduced:false }
}
function validAppearance(data) {
  return data && typeof data === 'object' && ['dark','light'].includes(data.theme) &&
    typeof data.splash === 'boolean' && typeof data.reduced === 'boolean'
}
function colors() {
  const dark = splashFlags.theme === 'dark'
  return { color:dark?'#0e0f15':'#f4f4f9',symbolColor:dark?'#fafafa':'#181728',height:36 }
}
handle('studio:appearance', async data => {
  if (!validAppearance(data)) throw new Error('Invalid appearance')
  const values = {theme:data.theme, splash:data.splash, reduced:data.reduced}
  const temp = uiFile + randomUUID()
  await fsp.writeFile(temp, JSON.stringify(values), {flag:'wx'})
  await fsp.rename(temp,uiFile)
  splashFlags = values
  nativeTheme.themeSource = values.theme
  if (window && !window.isDestroyed()) {
    window.setTitleBarOverlay(colors())
    window.setBackgroundColor(colors().color)
  }
})
function fitOverlay() {
  if (!window || !overlay || window.isDestroyed()) return
  const [width,height] = window.getContentSize()
  overlay.setBounds({ x:0, y:0, width, height })
}
function closeOverlay() {
  if (!overlay) return
  const view = overlay
  overlay = null
  if (window && !window.isDestroyed()) window.contentView.removeChildView(view)
  if (!view.webContents.isDestroyed()) view.webContents.close()
  if (window && !window.isDestroyed()) window.webContents.focus()
}
function bootProgress(step, logo = null) {
  if (!overlay || overlay.webContents.isDestroyed()) return
  bootState = { ...bootState, step, logo }
  overlay.webContents.send('boot:state',bootState)
}
function logoPosition(rect) {
  const scale = window.webContents.getZoomFactor()
  if (!rect || !['x','y','width','height'].every(k=>Number.isFinite(rect[k]) && Math.abs(rect[k]) < 16000) ||
      rect.width<=0 || rect.height<=0) return null
  return {x:rect.x*scale, y:rect.y*scale, width:rect.width*scale, height:rect.height*scale}
}
async function showOverlay(replay = false, logo = null) {
  if (overlay || !window) return
  bootState = {language, reduced:splashFlags.reduced, replay, step:replay?4:0, logo}
  const view = overlay = new WebContentsView({webPreferences:{
    preload:path.join(__dirname,'boot','bridge.js'),sandbox:true,contextIsolation:true,nodeIntegration:false,
    webSecurity:true,spellcheck:false,partition:'forge-boot',backgroundThrottling:true,
  }})
  view.setBackgroundColor('#00000000')
  const wc = view.webContents
  wc.setWindowOpenHandler(()=>({action:'deny'}))
  wc.on('will-navigate',event=>event.preventDefault())
  wc.on('will-attach-webview',event=>event.preventDefault())
  window.contentView.addChildView(view)
  fitOverlay()
  try {
    await wc.loadURL(bootOrigin+'index.html')
    if (view===overlay) wc.focus()
  } catch { if(view===overlay) closeOverlay() }
}
ipcMain.on('boot:listening', event=>{
  if (overlay && event.senderFrame===overlay.webContents.mainFrame) event.sender.send('boot:state',bootState)
})
ipcMain.on('boot:finish', event=>{
  if (overlay && event.senderFrame===overlay.webContents.mainFrame && bootState.step===4) closeOverlay()
})
ipcMain.on('boot:skip', event=>{
  if (overlay && event.senderFrame===overlay.webContents.mainFrame && bootState.step===4) closeOverlay()
})
handle('studio:ready', rect=>{
  clearTimeout(startupTimer)
  bootProgress(4,logoPosition(rect))
  if (window && !window.isVisible()) window.show()
})
handle('studio:replay', async rect=>showOverlay(true,logoPosition(rect)))
handle('studio:camera', async ()=>{
  if (!window.isFocused()) return false
  const owner=window
  const result=await dialog.showMessageBox(owner,{
    type:'question',title:'Forge AI Studio',
    message:tr('Включить камеру для проверки модели?', 'Use the camera to test this model?'),
    detail:tr('Кадры обрабатываются локально, без сохранения и отправки.', 'Frames are processed locally without saving or uploading them.'),
    buttons:[tr('Отмена','Cancel'),tr('Включить камеру','Use camera')],defaultId:0,cancelId:0,
  })
  if (result.response!==1 || owner!==window || owner.isDestroyed()) return false
  cameraUntil=Date.now()+10000
  return true
})
function protectSession() {
  const local=(wc,url)=>window && service && wc===window.webContents &&
    typeof url==='string' && (url===service.origin || url.startsWith(service.origin+'/'))
  const media=(wc,permission,url)=>permission==='media' && local(wc,url) && Date.now()<cameraUntil
  const s=session.defaultSession
  s.setPermissionCheckHandler((wc,permission,origin,info)=>
    Boolean(media(wc,permission,origin) && info.mediaType==='video'))
  s.setPermissionRequestHandler((wc,permission,callback,info)=>{
    const allowed=Boolean(media(wc,permission,info.requestingUrl) && info.isMainFrame!==false &&
      Array.isArray(info.mediaTypes) && info.mediaTypes.length===1 && info.mediaTypes[0]==='video')
    if(allowed)cameraUntil=0
    callback(allowed)
  })
  s.on('will-download', event=>event.preventDefault())
  // The token never appears in a URL, DOM, renderer storage or a command line.
  s.webRequest.onBeforeRequest((details,cb)=>{
    const ok=service && (details.url.startsWith(service.origin+'/') || /^(data|blob):/.test(details.url))
    cb({cancel:!ok})
  })
  s.webRequest.onBeforeSendHeaders((details,cb)=>{
    const { requestHeaders }=details
    if(window && service && details.webContentsId===window.webContents.id &&
        details.method==='POST' && details.url.startsWith(service.origin+'/api/') &&
        (!details.frame || details.frame===window.webContents.mainFrame) &&
        (!requestHeaders.Origin || requestHeaders.Origin===service.origin)) {
      requestHeaders['X-Forge-Token']=service.token
    }
    cb({requestHeaders})
  })
}

async function askDetach() {
  if(!service) return false
  const response=await fetch(service.origin+'/api/detach',{
    method:'POST',body:'{}',redirect:'error',signal:AbortSignal.timeout(2500),
    headers:{'Content-Type':'application/json','X-Forge-Token':service.token},
  })
  if(!response.ok) throw new Error('Unavailable')
  return Boolean((await response.json()).busy)
}
async function requestClose(event) {
  if(closing || !service) return
  event.preventDefault()
  const owner=window
  if(!owner || owner.exitPending) return
  owner.exitPending=true
  try{
    if(await askDetach()){
      if(owner.isDestroyed())return
      const result=await dialog.showMessageBox(owner,{
        type:'info',title:'Forge AI Studio',
        message:tr('В студии есть активные задачи.', 'Studio has active tasks.'),
        detail:tr('Дождитесь завершения или приостановите запуск и активные задачи перед выходом.', 'Wait for completion or pause the queue and active jobs before exiting.'),
        buttons:[tr('Открыть очередь','Open queue'),tr('Остаться','Stay')],defaultId:0,cancelId:1,
      })
      if(result.response===0 && !owner.isDestroyed())owner.webContents.send('studio:queue')
      return
    }
  } catch {
    // If the local service is already gone, no work is interrupted by closing the UI.
    if(!owner.isDestroyed()){
      const result=await dialog.showMessageBox(owner,{
        type:'warning',title:'Forge AI Studio',message:tr('Статус задач неизвестен. Закрыть окно?', 'Job status is unknown. Close the window?'),
        buttons:[tr('Остаться','Stay'),tr('Закрыть','Close')],defaultId:0,cancelId:0,
      })
      if(result.response!==1)return
    }
  } finally { owner.exitPending=false }
  closing=true
  if(!owner.isDestroyed())owner.close()
}

async function openStudio() {
  if (!['ru','en'].includes(language)) {
    const suggested=process.argv.find(arg=>/^--forge-language=(ru|en)$/.test(arg))
    language = suggested ? suggested.slice(-2) : app.getLocale().startsWith('ru') ? 'ru' : 'en'
  }
  splashFlags=readAppearance()
  nativeTheme.themeSource=splashFlags.theme
  Menu.setApplicationMenu(null)
  privateBootProtocol()
  protectSession()
  window = new BrowserWindow({
    title: 'Forge AI Studio',width:1550,height:910,minWidth:640,minHeight:520,
    backgroundColor:colors().color,show:false,autoHideMenuBar:true,titleBarStyle:'hidden',titleBarOverlay:colors(),
    icon:path.join(__dirname,'forge.ico'),webPreferences:{
      nodeIntegration:false,sandbox:true,contextIsolation:true,webSecurity:true,
      preload:path.join(__dirname,'preload.cjs'),spellcheck:false,
    },
  })
  window.webContents.setWindowOpenHandler(()=>({action:'deny'}))
  window.webContents.on('will-navigate',event=>{
    if(!service || ![service.origin+'/',service.origin+'/en/'].includes(event.url))event.preventDefault()
  })
  window.webContents.on('will-attach-webview',event=>event.preventDefault())
  window.webContents.on('before-input-event',(event,input)=>{
    if(input.type!=='keyDown'||!input.control)return
    if(['Equal','Minus','Digit0','NumpadAdd','NumpadSubtract'].includes(input.code)){
      event.preventDefault()
      const delta=['Equal','NumpadAdd'].includes(input.code) ? .1 : -.1
      const scale=input.code==='Digit0'?1:window.webContents.getZoomFactor()+delta
      window.webContents.setZoomFactor(Math.max(.75,Math.min(2,scale)))
    }
  })
  window.on('resize',fitOverlay)
  window.on('close',requestClose)
  window.on('closed',()=>{clearTimeout(startupTimer);closeOverlay();window=null})
  const startup=splashFlags.splash ? showOverlay() : Promise.resolve()
  const pending=connect()
  pending.catch(()=>{})
  await startup
  if (window && splashFlags.splash) window.show()
  bootProgress(1)
  service=await pending
  if (!service) return
  const lost=()=>{
    if(!service || closing || !window || window.isDestroyed())return
    service=undefined
    dialog.showErrorBox('Forge AI Studio',tr(
      'Связь с локальной студией прервалась. Откройте студию заново и проверьте очередь. Сохранённые точки останутся в библиотеке.',
      'The studio service stopped. Reopen the studio and check the queue. Saved checkpoints remain in the library.'))
    app.quit()
  }
  child.once('exit',lost)
  if(child.exitCode!==null){ lost(); return }
  if(!window){await askDetach().catch(()=>{});return}
  bootProgress(2)
  const entry=service.origin+(language==='en'?'/en/':'/')
  window.webContents.once('dom-ready',()=>bootProgress(3))
  startupTimer=setTimeout(()=>{closeOverlay();window?.show()},15000)
  await window.loadURL(entry)
  if(window && !window.isVisible()) window.show()
  if(cudaWarning && window && !closing) {
    void dialog.showMessageBox(window,{
      type:'warning',title:'Forge AI Studio',
      message:tr('CUDA недоступна. Студия запущена на CPU.', 'CUDA is unavailable. The studio is running on CPU.'),
      detail:tr('Проверьте драйвер NVIDIA и целостность установки. Если вы переносили программу, установите её заново в новую папку и добавьте CUDA через мастер. Проекты сохранятся.',
        'Check the NVIDIA driver and installation files. If you moved the app, reinstall it in a new folder and add CUDA through setup. Your projects will be preserved.'),
      buttons:[tr('Продолжить','Continue')],defaultId:0,cancelId:0,
    }).catch(()=>{})
  }
}


if (!app.requestSingleInstanceLock()) app.quit()
else {
  app.on('second-instance', () => {
    if (!window) return
    if (window.isMinimized()) window.restore()
    window.show()
    window.focus()
  })
  app.whenReady().then(openStudio).catch(err => {
    dialog.showErrorBox('Forge AI Studio', (err.message || '').startsWith('Не найдено') ||
      /^(Управляющий|Missing runtime|The local service)/.test(err.message) ? err.message : tr('Не удалось открыть окно. Проверьте установку приложения.', 'Could not open the studio. Check the installation.'))
    app.quit()
  })
  app.on('will-quit',releaseService)
  app.on('window-all-closed',()=>{
    releaseService()
    app.quit()
  })
}
