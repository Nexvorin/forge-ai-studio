// Real Electron and the local worker. Only the bundled CC0 photos or synthetic data and a clean, disposable profile.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { coverage } from './vision-coverage.mjs'

const root = fileURLToPath(new URL('../..', import.meta.url))
const { _electron } = createRequire(path.join(root, 'frontend/package.json'))('playwright-core')
const build = path.join(root, 'build/reforge')
const runtime = path.join(build, 'venv')
const executablePath = path.join(build, 'packaging/electron/electron.exe')
for (const filename of [executablePath, path.join(runtime, 'Scripts/python.exe'), path.join(root,'frontend/dist/index.html')]) {
  assert.ok(existsSync(filename), 'Prepare the Reforge test build first')
}
const parent = path.join(build, 'vision-test')
mkdirSync(parent, { recursive: true })
const suite = mkdtempSync(path.join(parent, 'ui-'))
function makeDir(name) {
  const folder = path.join(suite, name)
  mkdirSync(folder, { recursive: true })
  return folder
}
const env = {
  FORGE_AI_ROOT: makeDir('data'), FORGE_HOME: makeDir('home'), FORGE_SESSION_DIR: makeDir('service'),
  FORGE_CACHE: makeDir('cache'), FORGE_RUNTIME: runtime, FORGE_SOFTWARE_UI: '1',
  FORGE_TEST_UI: path.join(suite,'dist'),
  LOCALAPPDATA: makeDir('local'), APPDATA: makeDir('roaming'), USERPROFILE: makeDir('profile'),
  TMP: makeDir('tmp'), TEMP: makeDir('tmp'), HF_HOME: makeDir('cache/hf'),
  CUDA_VISIBLE_DEVICES: '-1', HF_HUB_OFFLINE: '1', HF_HUB_DISABLE_TELEMETRY: '1', TRANSFORMERS_OFFLINE: '1',
  PYTHONUTF8: '1', PYTHONNOUSERSITE: '1', PYTHONDONTWRITEBYTECODE: '1', OMP_NUM_THREADS: '2', MKL_NUM_THREADS: '2',
}
const source=process.argv.slice(2).find(arg=>!arg.startsWith('--')) || ''
const captionsOnly=process.argv.includes('--captions')
const localTransfer=process.argv.includes('--transfer')
const zoomOnly=process.argv.includes('--zoom')
const hardwareOnly=process.argv.includes('--hardware')
const galleryOnly=process.argv.includes('--gallery')
assert.ok(!source || /^build-[a-f0-9]{32}$/.test(source),'Use a project UI build from the vision test directory')
cpSync(path.join(source?path.join(parent,source):path.join(root,'frontend'),'dist'),env.FORGE_TEST_UI,{recursive:true})
for (const name of ['SystemRoot', 'windir', 'PATH', 'PATHEXT', 'ComSpec', 'ProgramFiles', 'ProgramW6432','NUMBER_OF_PROCESSORS']) {
  if(process.env[name]) env[name] = process.env[name]
}
const shots = makeDir('shots')
const problems = []
let stage = 'starting'
let app, page
function marker(name) { return page.locator('[data-learn="' + name + '"]:visible').first() }
function step(name) {
  stage = name
  console.log('vision | ' + name)
}
async function inspect(name) {
  await page.evaluate(async () => {
    await document.fonts.ready
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
  })
  await page.screenshot({path: path.join(shots, name + '.png'), animations: 'disabled'})
  const overflow = await page.evaluate(() => [...document.querySelectorAll(
    'body,main,.vision,.v-tasks,.v-source-grid,.v-settings,.v-predict,.v-stage,.v-editor,.v-exports,.im-auto-caption'
  )].filter(el=>el.offsetWidth && el.scrollWidth-el.clientWidth > 3).map(el=>el.className || el.tagName))
  assert.equal(overflow.length, 0, 'Horizontal overflow at ' + name + ' in ' + overflow.join(' '))
  assert.equal(await page.locator(':is(.vision,.imaging) [role="alert"]:visible').count(),0,'Unexpected visible error')
}
async function screenshotTop(name) {
  await page.locator('main').evaluate(el=>el.scrollTo({top:0,behavior:'instant'}))
  await inspect(name)
}
async function language(lang) {
  const target = page.locator('html[lang=' + lang + ']')
  if(!await target.count()) await page.locator('button.locale:visible').click()
  await target.waitFor({state:'attached'})
}
async function coach(name) {
  const button = page.locator('[data-learn="' + name + '"].lesson-focus:visible')
  await button.waitFor()
  return button
}
async function lesson(number) {
  await marker('nav-lessons').click()
  await page.locator('.lesson-item').nth(number-1).click()
  await page.locator('.lesson-description .btn-primary').click()
  await page.locator('.lesson-coach').waitFor()
}
async function captions() {
  step('caption input')
  const pictures=makeDir('squares')
  const folder=makeDir('tiny-blip')
  execFileSync(path.join(runtime,'Scripts/python.exe'),['-B','-c',[
    "import runpy,sys",
    "from pathlib import Path",
    "from PIL import Image",
    "make=runpy.run_path('tests/test_image_captions.py')['write_tiny_blip']",
    "make(Path(sys.argv[1]))",
    "for color in ('red','blue'): Image.new('RGB',(42,42),color).save(Path(sys.argv[2])/(color+'.png'))",
  ].join('\n'),folder,pictures],{cwd:root,env,windowsHide:true,stdio:'ignore',timeout:90000})
  const btn = name=>page.getByRole('button',{name,exact:true})
  await marker('topic-imaging').click()
  await page.locator('.imaging textarea').first().fill(pictures)
  await btn('Импортировать').click()
  await marker('image-caption').waitFor({timeout:90000})
  await marker('image-caption').click()
  const start=marker('image-caption-start')
  assert.ok(await start.isDisabled(),'Empty folder should not start a job')
  await inspect('caption-settings')
  await page.setViewportSize({width:640,height:620})
  await inspect('caption-settings-compact')
  await page.setViewportSize({width:1672,height:941})
  await page.locator('.im-auto-caption .path-field input').fill(folder)
  step('local BLIP')
  await start.click()
  await page.locator('.im-grid').getByText('red square',{exact:true}).waitFor({timeout:90000})
  await page.locator('.im-grid').getByText('blue square',{exact:true}).waitFor()
  await screenshotTop('caption-predictions')
  step('manual correction')
  await page.locator('.im-grid').getByText('red square',{exact:true}).click()
  await page.locator('.im-details textarea').fill('красный квадрат')
  await page.locator('.im-toolbar').getByRole('button',{name:/Сохранить версию/}).click()
  await marker('image-caption').waitFor({timeout:90000})
  await page.locator('.im-grid').getByText('красный квадрат',{exact:true}).waitFor()
  await language('en')
  await marker('image-caption').click()
  await inspect('caption-en')
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
async function gallery() {
  step('recognition screenshots')
  await marker('topic-vision').click()
  await page.locator('.v-drop').waitFor()
  await page.mouse.move(50,650)
  await screenshotTop('vision-new')
  await page.getByRole('button',{name:'Учебный пример'}).click()
  await page.locator('.v-duo img').nth(1).waitFor()
  await marker('vision-import').click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  const notices=page.locator('.toasts .toast .btn')
  if(await notices.count())await notices.first().click()
  await page.locator('.toasts .toast').first().waitFor({state:'detached'})
  await page.mouse.move(50,650)
  await screenshotTop('vision-gallery')
  await page.locator('.v-source-grid [data-learn="step-2"]').click()
  await language('en')
  await page.locator('.v-augment img').nth(1).waitFor()
  await page.mouse.move(50,650)
  await screenshotTop('vision-settings-en')
  await language('ru')
  await marker('step-1').click()
  await page.getByRole('button',{name:'Другие данные'}).click()
  await page.locator('.v-tasks button').nth(1).click()
  await marker('vision-import').click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  await page.locator('.v-gallery button').nth(2).click()
  await page.locator('.v-stage svg').waitFor()
  await page.locator('.v-editor-aside section .v-chip').first().click()
  await page.mouse.move(50,650)
  await inspect('vision-editor')
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
async function transfer() {
  step('offline transfer')
  const weights=path.join(parent,'cache/resnet18/model.safetensors')
  assert.ok(existsSync(weights),'Optional local ResNet-18 fixture is absent')
  assert.equal(statSync(weights).size,46807446)
  assert.equal(createHash('sha256').update(readFileSync(weights)).digest('hex'),
    '80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612','Unexpected test fixture')
  await marker('topic-vision').click()
  await page.getByRole('button',{name:'Учебный пример'}).click()
  await marker('vision-import').click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  await page.locator('.v-source-grid [data-learn="step-2"]').click()
  const initial=page.locator('.v-settings select').first()
  await initial.selectOption('resnet')
  const fetch=page.locator('.v-source-license button').last()
  await fetch.waitFor()
  assert.ok(await fetch.isDisabled(),'An external download needs the user to agree')
  await screenshotTop('vision-source-details')
  await initial.selectOption('local')
  await page.locator('.v-settings .path-field input').fill(weights)
  await marker('vision-start').click()
  await page.mouse.move(50,650)
  await page.locator('.study-preview .v-odds').waitFor({timeout:90000})
  await screenshotTop('vision-transfer')
  await page.locator('[data-learn=vision-test]:enabled').waitFor({timeout:90000})
  await screenshotTop('vision-transfer-complete')
  await marker('vision-test').click()
  step('bundled photos')
  await app.evaluate(({dialog},files)=>{
    const saved=dialog.showOpenDialog
    dialog.showOpenDialog=async()=>{
      dialog.showOpenDialog=saved
      return {canceled:false,filePaths:files}
    }
  },['cats/03.jpg','dogs/08.jpg'].map(file=>path.join(root,'examples/pets',file)))
  await page.locator('.v-predict [data-learn=vision-test]').click()
  await page.locator('.v-test-area .v-odds').waitFor({timeout:90000})
  await page.locator('.v-test-area [title="Вперёд"]').click()
  await page.locator('.v-test-area [title="08.jpg"]').waitFor()
  await page.locator('.v-test-area .v-photo').click()
  await page.locator('.v-full img').waitFor()
  await page.keyboard.press('Escape')
  await page.getByRole('button',{name:'Новый проект'}).click()
  await page.locator('.v-drop').waitFor()
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
async function hardware() {
  step('hardware inventory and CPU test')
  await marker('nav-settings').click()
  await page.locator('.system-tools button').nth(1).click()
  const cpu = page.getByRole('button',{name:'Проверить CPU',exact:true})
  const gpu = page.getByRole('button',{name:'Проверить GPU',exact:true})
  await cpu.waitFor()
  if(await gpu.count()) assert.ok(await gpu.isDisabled(),'CUDA must be disabled in the UI fixture')
  await cpu.click()
  const report = page.getByTestId('device-report')
  await report.waitFor({timeout:40000})
  assert.match(await report.innerText(),/Рекомендуем для обучения · FP32/)
  await screenshotTop('hardware')
  await language('en')
  await report.getByText('Computation and gradients').waitFor()
  assert.match(await report.innerText(),/Recommended for training · FP32/)
  await screenshotTop('hardware-en')
  for(const width of [640, 320]) {
    await page.setViewportSize({width,height:620})
    await report.evaluate(el=>el.scrollIntoView({block:'center',behavior:'instant'}))
    await inspect('hardware-en-'+width)
    const overflow = await report.evaluate(el=>[el,el.closest('section')].some(x=>x.scrollWidth > x.clientWidth+3))
    assert.ok(!overflow,'Compatibility report overflows at width '+width)
  }
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
async function zoomChecks() {
  const issues=[]
  async function setScale(width,height,scale) {
    const physical=await app.evaluate(({BrowserWindow},[w,h,factor])=>{
      const owner=BrowserWindow.getAllWindows().find(w=>w.webContents.getURL().startsWith('http://127.0.0.1:'))
      owner.setContentSize(w,h)
      owner.webContents.setZoomFactor(factor)
      return owner.getContentSize()
    },[width,height,scale])
    await page.waitForFunction(([w,h,factor])=>Math.abs(innerWidth-w/factor)<=2 &&
      Math.abs(innerHeight-h/factor)<=2,[...physical,scale],{timeout:1000}).catch(()=>{})
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))))
    const actual=await page.evaluate(()=>[innerWidth,innerHeight])
    assert.ok(Math.abs(actual[0]-physical[0]/scale)<=2 && Math.abs(actual[1]-physical[1]/scale)<=2,
      'Physical and CSS viewport sizes differ from the requested scale '+scale+' ('+actual.join('x')+')')
  }
  async function check(name,focus) {
    step('zoom '+name)
    for (const [width,height,scale] of [[1280,720,1.25],[960,720,1.5],[640,520,2]]){
      await setScale(width,height,scale)
      const tag=name+'-'+Math.round(100*scale)
      if(name==='lesson' && scale===2){
        const row=page.locator('.lesson-coach .coach-row')
        const controls=row.getByRole('button')
        assert.equal(await controls.count(),3)
        const visible=await row.evaluate(el=>{
          const limits=el.closest('.lesson-coach').getBoundingClientRect()
          return [...el.querySelectorAll('button')].every(button=>{
            const box=button.getBoundingClientRect()
            return box.width>=24 && box.height>=24 && box.left>=limits.left &&
              box.right<=limits.right && box.top>=limits.top && box.bottom<=limits.bottom
          })
        })
        assert.ok(visible,'Coach controls must remain reachable')
        await row.locator('[title="Свернуть подсказку"]').click()
        await row.locator('[title="Развернуть подсказку"]').click()
        await row.locator('[title="Показать нужный элемент"]').click()
      }
      if(focus) await page.locator(focus).first().evaluate(el=>el.scrollIntoView({block:'center',behavior:'instant'}))
      else await page.locator('main').evaluate(el=>el.scrollTo({top:0,behavior:'instant'}))
      await page.evaluate(async()=>{
        await document.fonts.ready
        await Promise.all(document.getAnimations().filter(a=>a.effect?.getComputedTiming().endTime<800)
          .map(a=>a.finished.catch(()=>{})))
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
      })
      // Playwright's CSS clip at non-unit native zoom can omit the right
      // or bottom area. Capture the full Electron content surface instead.
      const photo=await app.evaluate(async({BrowserWindow})=>{
        const owner=BrowserWindow.getAllWindows().find(w=>w.webContents.getURL().startsWith('http://127.0.0.1:'))
        return (await owner.webContents.capturePage()).toPNG().toString('base64')
      })
      writeFileSync(path.join(shots,'zoom-'+tag+'.png'),Buffer.from(photo,'base64'),{flag:'wx'})
      const bad=await page.evaluate(()=>{
        const selectors=['body','main','.workspace','.app-top','.topbar','.study-steps','.study-cards','.study-graph-head',
          '.study-main','.study-preview','.study-explain','.study-telemetry','.vision','.v-tasks','.v-source-grid',
          '.v-settings','.v-predict','.v-stage','.v-editor','.v-exports','.v-drop','.v-source .panel',
          '.v-editor footer','.v-editor header','.v-editor .modal-content','.lesson-coach','.coach-row',
          '.v-editor-aside','.v-presets','.menu-modal','.im-auto-caption']
        const errors=[]
        const stage=document.querySelector('.v-editor .v-stage')
        if(stage){
          const viewport=stage.closest('.modal-content')
          if(stage.clientHeight>viewport.clientHeight)errors.push(['drawing stage clipped',viewport.clientHeight,stage.clientHeight])
        }
        for(const node of document.querySelectorAll(selectors.join(','))){
          if(!node.offsetWidth||node.scrollWidth<=node.clientWidth+3)continue
          errors.push([node.className||node.tagName,node.clientWidth,node.scrollWidth])
        }
        return errors
      })
      if (bad.length)issues.push([tag,bad])
    }
    await setScale(1672,941,1)
  }
  await check('home')
  await marker('topic-vision').click()
  await page.locator('.v-drop').waitFor()
  await check('source')
  await lesson(4)
  await check('lesson')
  await (await coach('vision-import')).click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  await check('gallery')
  await page.locator('.v-source-grid [data-learn="step-2"]').click()
  await coach('vision-start')
  await marker('mode').locator('button').last().click()
  await check('pro','.v-settings .grid2')
  await marker('mode').locator('button').first().click()
  await page.locator('.v-presets button').first().click()
  await marker('vision-start').click()
  await page.locator('[data-learn=vision-test]:enabled').waitFor({timeout:90000})
  await check('monitor','.study-graph')
  await check('preview','.study-preview')
  await (await coach('vision-test')).click()
  await page.locator('.lesson-coach').getByRole('button',{name:'Завершить'}).click()
  await check('predict','.v-predict .tabbar')
  await lesson(5)
  await (await coach('vision-import')).click()
  await page.locator('.v-stage svg').waitFor({timeout:90000})
  await check('editor','.v-stage')
  if(issues.length)console.log('Overflow',JSON.stringify(issues))
  assert.equal(issues.length,0,'Horizontal overflow in the zoom checks')
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
async function scenario() {
  app = await _electron.launch({
    executablePath, cwd: root, env,
    args: [path.join(root, 'desktop'), '--lang=ru', '--disable-background-networking',
      '--disable-component-update', '--disable-gpu', '--use-fake-device-for-media-stream'],
    timeout:60000,
  })
  // Electron's own session denies non-local requests. Observe it without
  // intercepting the splash file or the application's private handshake.
  app.context().on('request', request => {
    const url = new URL(request.url())
    if(['http:','https:'].includes(url.protocol) && url.hostname!=='127.0.0.1') problems.push('outbound request')
  })
  await app.firstWindow({timeout:60000})
  const ready = Date.now()+60000
  while(!page && Date.now()<ready && app.process().exitCode===null) {
    for (const candidate of app.windows()) {
      if(!candidate.isClosed() && candidate.url().startsWith('http://127.0.0.1:') &&
          await candidate.locator('[data-learn="topic-vision"]').count().catch(()=>0)) {
        page = candidate
        break
      }
    }
    if(!page) await new Promise(resolve=>setTimeout(resolve,150))
  }
  assert.ok(page,'No studio window')
  page.setDefaultTimeout(30000)
  page.on('pageerror',()=>problems.push('unhandled exception'))
  page.on('response',response=>{
    const endpoint = new URL(response.url()).pathname
    if(!response.ok() && /^\/api\/(vision_\w+|submit)$/.test(endpoint)) console.error(endpoint, response.status())
  })
  page.on('requestfailed',request=>{
    const endpoint = new URL(request.url()).pathname
    if(request.failure()?.errorText!=='net::ERR_ABORTED' && /^\/api\/(vision_\w+|submit)$/.test(endpoint)) console.error(endpoint, 'failed')
  })
  await marker('topic-vision').waitFor({timeout:60000})
  if(!zoomOnly)await page.setViewportSize({width:1672,height:941})
  await language('ru')
  if(hardwareOnly) return hardware()
  if(captionsOnly) return captions()
  if(localTransfer) return transfer()
  if(zoomOnly) return zoomChecks()
  if(galleryOnly) return gallery()
  if(process.argv.includes('--coverage')) {
    await coverage({page,env,root,suite,runtime,marker,inspect,step})
    assert.equal(problems.length,0,'Unexpected external request or page exception')
    return
  }

  const large = {width:1672,height:941}
  const tiny = {width:640,height:620}
  const btn = name=>page.getByRole('button',{name,exact:true})
  const compact = async name=>{
    await page.setViewportSize(tiny)
    await screenshotTop(name+'-compact')
    await page.setViewportSize(large)
  }
  step('new-project')
  await marker('topic-vision').click()
  const tasks=page.locator('.v-tasks button')
  await tasks.nth(1).hover()
  assert.equal(await tasks.nth(0).getAttribute('aria-pressed'),'true')
  assert.equal(await tasks.nth(1).getAttribute('aria-pressed'),'false')
  assert.notEqual(await tasks.nth(0).evaluate(el=>getComputedStyle(el).boxShadow),
    await tasks.nth(1).evaluate(el=>getComputedStyle(el).boxShadow))
  await inspect('vision-start')
  await compact('vision-start')
  await language('en')
  await inspect('vision-start-en')
  await language('ru')

  step('photos')
  await lesson(4)
  await page.locator('.v-duo img').first().waitFor()
  await screenshotTop('vision-pets')
  await (await coach('vision-import')).click()
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  await coach('step-2')
  await screenshotTop('vision-data')
  await compact('vision-data')
  await page.locator('.v-source-grid [data-learn="step-2"]').click()

  step('settings')
  await coach('vision-start')
  const name=page.locator('.v-settings input').first()
  await name.fill('Vision 42')
  await marker('mode').locator('button').last().click()
  await language('en')
  assert.equal(await name.inputValue(),'Vision 42','Draft was lost on language switch')
  await screenshotTop('vision-settings-pro-en')
  await compact('vision-settings-pro-en')
  await language('ru')
  await marker('mode').locator('button').first().click()
  await name.fill('Кошки и собаки')
  await page.locator('[data-learn=vision-start]:enabled').waitFor()
  await page.locator('.v-augment img').first().waitFor()
  await screenshotTop('vision-settings')
  await (await coach('vision-start')).click()

  step('training')
  await page.locator('.study-preview .v-odds').waitFor({timeout:90000})
  await screenshotTop('vision-training')
  await btn('Пауза').click()
  await btn('Продолжить').waitFor({timeout:90000})
  await inspect('vision-paused')
  await btn('Продолжить').click()
  await page.locator('[data-learn=vision-test]:enabled').waitFor({timeout:90000})
  await coach('vision-test')
  await screenshotTop('vision-complete')
  await compact('vision-complete')
  await (await coach('vision-test')).click()
  await page.locator('.lesson-coach').getByRole('button',{name:'Завершить'}).click()

  step('prediction')
  await btn('Проверить тестовую выборку').click()
  await page.locator('.v-test-area .v-odds').waitFor({timeout:90000})
  await screenshotTop('vision-predict')
  await compact('vision-predict')
  await marker('vision-export').click()
  await page.locator('.v-predict aside .job-progress > .row').waitFor({timeout:90000})

  step('on-device video')
  const mediaFiles=()=>readdirSync(env.FORGE_HOME,{recursive:true})
    .filter(file=>/\.(?:png|jpe?g|jfif|gif|webp|bmp|mp4|webm|mov)$/i.test(file)).sort()
  const beforeMedia=mediaFiles()
  const mediaCounts={vision_session:0,vision_frame:0,vision_end:0}
  page.on('response',response=>{
    const action=new URL(response.url()).pathname.split('/').pop()
    if(response.ok() && Object.hasOwn(mediaCounts,action))mediaCounts[action]++
  })
  async function stopAndCheck(button) {
    const [closed]=await Promise.all([
      page.waitForResponse(r=>new URL(r.url()).pathname==='/api/vision_end'),btn(button).click()
    ])
    assert.ok(closed.ok() && (await closed.json()).ended,'Live worker did not close')
    assert.equal(await page.locator('.v-player').evaluate(v=>v.srcObject===null && !v.getAttribute('src')),true)
    assert.deepEqual(mediaFiles(),beforeMedia,'Preview media appeared in the local library')
  }
  await page.getByText('Видео',{exact:true}).click()
  await page.locator('.v-predict input[type=file]').evaluate(async input=>{
    const canvas=document.createElement('canvas')
    canvas.width=160;canvas.height=120
    const ctx=canvas.getContext('2d')
    const stream=canvas.captureStream(10)
    const recording=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8'})
    const chunks=[]
    recording.ondataavailable=e=>chunks.push(e.data)
    const done=new Promise(resolve=>recording.onstop=resolve)
    recording.start()
    for(let i=0;i<8;i++){
      ctx.fillStyle='#192853';ctx.fillRect(0,0,160,120)
      ctx.fillStyle='#ffac32';ctx.fillRect(20+i*10,20,40,40)
      await new Promise(resolve=>setTimeout(resolve,110))
    }
    recording.stop()
    await done
    stream.getTracks().forEach(track=>track.stop())
    const transfer=new DataTransfer()
    transfer.items.add(new File(chunks,'moving-square.webm',{type:'video/webm'}))
    input.files=transfer.files
    input.dispatchEvent(new Event('change',{bubbles:true}))
  })
  await btn('Проверить видео локально').click()
  await page.locator('.v-predict .v-odds').waitFor({timeout:90000})
  await inspect('vision-video')
  await stopAndCheck('Закрыть видео')
  await page.locator('.v-predict .v-odds').waitFor({state:'detached'})
  assert.ok(mediaCounts.vision_frame>=1)
  const videoFrames=mediaCounts.vision_frame

  step('synthetic camera')
  // Chromium is also launched with the fake device flag. No hardware camera is used.
  await page.evaluate(()=>{
    let calls=0
    const stream=()=>{const canvas=document.createElement('canvas')
      canvas.width=128;canvas.height=128
      const ctx=canvas.getContext('2d')
      const video=canvas.captureStream(8)
      const timer=setInterval(()=>{ctx.fillStyle='#733ad1';ctx.fillRect(0,0,128,128)},120)
      const track=video.getVideoTracks()[0]
      window.fakeTrack=track
      const stop=track.stop.bind(track)
      track.stop=()=>{clearInterval(timer);stop()}
      return video
    }
    Object.defineProperty(navigator.mediaDevices,'getUserMedia',{value:async constraints=>{
      if(constraints.audio!==false)throw Error('Only muted frames are allowed')
      calls++
      return stream()
    }})
    window.fakeCalls=()=>calls
  })
  await page.getByText('Камера',{exact:true}).click()
  assert.equal(await page.evaluate(()=>window.fakeCalls()),0,'Camera opened without a click')
  // Stub the native confirmation dialog in this test process only once the
  // page has replaced its camera with a synthetic canvas stream.
  const consent=async response=>{
    await page.bringToFront()
    await page.waitForFunction(()=>document.hasFocus(),null,{timeout:5000})
    return app.evaluate(({dialog},response)=>{
      const show=dialog.showMessageBox
      dialog.showMessageBox=async(owner,options)=>{
        if(options.message!=='Включить камеру для проверки модели?')throw Error('Unexpected native dialog')
        if(options.cancelId!==0 || options.defaultId!==0)throw Error('Camera defaults must decline')
        dialog.showMessageBox=show
        return {response,checkboxChecked:false}
      }
    },response)
  }
  await consent(0)
  await btn('Включить камеру и проверять кадры локально').click()
  await page.getByText('Доступ к камере не разрешён.',{exact:true}).waitFor()
  assert.equal(await page.evaluate(()=>window.fakeCalls()),0,'Camera opened after declining')
  assert.deepEqual(mediaCounts,{vision_session:1,vision_frame:videoFrames,vision_end:1})
  await consent(1)
  await btn('Включить камеру и проверять кадры локально').click()
  await page.locator('.v-predict .v-odds').waitFor({timeout:90000})
  assert.equal(await page.evaluate(()=>window.fakeCalls()),1)
  assert.ok(await page.locator('.v-player').evaluate(v=>v.muted && v.srcObject.getAudioTracks().length===0))
  await stopAndCheck('Выключить камеру')
  assert.equal(await page.evaluate(()=>window.fakeTrack.readyState),'ended')
  assert.equal(mediaCounts.vision_session,2)
  assert.equal(mediaCounts.vision_end,2)
  assert.ok(mediaCounts.vision_frame>videoFrames)

  step('repeat-lesson')
  await lesson(4)
  await coach('vision-import')
  await page.locator('.v-duo img').first().waitFor()
  assert.equal(await page.locator('.v-gallery').count(),0,'Repeated lesson kept its old dataset')
  await page.locator('.lesson-coach [title="Закрыть урок"]').click()

  step('annotation')
  await marker('nav-settings').click()
  await page.locator('.theme-option.light').click()
  await page.locator('html[data-theme=light]').waitFor({state:'attached'})
  await lesson(5)
  await (await coach('vision-import')).click()
  await page.locator('.v-stage svg').waitFor({timeout:90000})
  await coach('vision-draw')
  await inspect('vision-editor-light')
  await compact('vision-editor-light')
  const canvas=page.locator('.v-stage svg > image').first()
  const objects=page.locator('.v-editor-aside section .v-chip')
  const n=await objects.count()
  const box=await canvas.boundingBox()
  assert.ok(box)
  async function point(x,y) {await page.mouse.move(box.x+x*box.width,box.y+y*box.height,{steps:5})}
  async function line(x,y,r,b) {await point(x,y);await page.mouse.down();await point(r,b);await page.mouse.up()}
  await page.keyboard.press('b')
  await line(.615,.595,.855,.924)
  await coach('vision-save')
  assert.equal(await objects.count(),n+1)
  await page.keyboard.press('Control+z')
  assert.equal(await objects.count(),n)
  await page.keyboard.press('Control+y')
  assert.equal(await objects.count(),n+1)
  await page.keyboard.press('p')
  for(const [x,y] of [[.62,.21],[.86,.52],[.51,.56]]){
    await point(x,y);await page.mouse.down();await page.mouse.up()
  }
  await page.keyboard.press('Enter')
  assert.equal(await objects.count(),n+2)
  await page.keyboard.press('m')
  await line(.2,.72,.44,.76)
  assert.equal(await objects.count(),n+3)
  await page.keyboard.press('e')
  await line(.21,.72,.26,.735)
  await inspect('vision-editor-shapes')
  step('save lesson annotation')
  await (await coach('vision-save')).click()
  await page.locator('.lesson-coach .coach-title').getByText('Готово').waitFor({state:'attached'})
  // The lesson advances once the revision is durable. Navigation unlocks
  // separately after refreshing the rest of the library.
  await page.locator('.v-editor footer [title="Следующий кадр"]:enabled').waitFor()
  step('reopen and verify lesson annotation')
  await page.keyboard.press('Escape')
  await page.locator('.v-editor').waitFor({state:'detached'})
  await page.locator('.lesson-coach').getByRole('button',{name:'Завершить'}).click()
  await marker('vision-editor').click()
  await page.locator('.v-editor').waitFor()
  assert.equal(await objects.count(),n+3,'Editor changes did not survive re-opening')
  await page.keyboard.press('Escape')
  await marker('nav-lessons').click()
  assert.equal(await page.locator('.lesson-item span svg').count(),2,'Both lessons should be marked complete')
  assert.equal(problems.length,0,'Unexpected external request or page exception')
}
try {
  await scenario()
  console.log('vision | PASS')
} catch(error) {
  if(page && !page.isClosed()) await page.screenshot({path:path.join(shots,'failure.png')}).catch(()=>{})
  const message = error?.message?.split('\n')[0] || 'Unknown error'
  const safe = /https?:|token|password|session|data:image/i.test(message)?error.name:message.substring(0,160)
  console.error('vision | FAIL | '+stage+' | '+safe)
  process.exitCode = 1
} finally {
  if(app) {
    if(page && !page.isClosed()) await page.close().catch(()=>{})
    await app.close().catch(()=>{})
  }
  console.log('Screenshots in build/reforge/vision-test/'+path.basename(suite)+'/shots')
}
